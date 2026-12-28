"""Header-only safetensors inspection, architecture & module role detection, and metadata clearing.

Zero torch / numpy dependency: runs directly inside Plinth's lightweight web venv.
"""

from __future__ import annotations

import json
import os
import re
import struct
import uuid
from pathlib import Path
from typing import Any, Optional

from app.services.checkpoint_sanitizer import (
    CHUNK_SIZE,
    find_wrapped_keys,
    plan_key_changes,
    read_safetensors_header,
)

DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

QUANTIZED_INDICATORS = (
    ".absmax",
    ".quant_map",
    ".quant_state",
    ".qweight",
    ".qzeros",
    ".g_idx",
)


def _tensor_items(header: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (k, v)
        for k, v in header.items()
        if k != "__metadata__" and isinstance(v, dict) and "shape" in v
    ]


def _extract_hidden_size_and_layers(items: list[tuple[str, dict[str, Any]]]) -> tuple[Optional[int], int]:
    """Detect CLIP hidden size (768 for CLIP-L, 1280 for CLIP-G) and transformer layer count."""
    hidden_size: Optional[int] = None
    layer_indices: set[int] = set()
    layer_re = re.compile(r"(?:layers|resblocks)\.(\d+)\.")

    for key, meta in items:
        m = layer_re.search(key)
        if m:
            layer_indices.add(int(m.group(1)))
        shape = meta.get("shape") or []
        if hidden_size is None:
            if key.endswith("token_embedding.weight") and len(shape) == 2:
                hidden_size = int(shape[1])
            elif key.endswith("positional_embedding") and len(shape) == 2:
                hidden_size = int(shape[1])
            elif key.endswith("position_embedding.weight") and len(shape) == 2:
                hidden_size = int(shape[1])
            elif (key.endswith("ln_final.weight") or key.endswith("final_layer_norm.weight")) and len(shape) == 1:
                hidden_size = int(shape[0])

    return hidden_size, len(layer_indices)


def detect_module_role_from_header(header: dict[str, Any]) -> dict[str, Any]:
    """Classify a standalone safetensors module as vae, te1 (CLIP-L), te2 (CLIP-G), or unknown."""
    items = _tensor_items(header)
    keys = [k for k, _ in items]
    key_set = set(keys)

    has_unet = any(
        k.startswith("model.diffusion_model.") or k.startswith("unet.")
        for k in keys
    )
    if has_unet:
        return {
            "role": "checkpoint",
            "label": "Checkpoint",
            "hidden_size": None,
            "layer_count": 0,
            "key_count": len(keys),
        }

    # Check VAE
    vae_markers = (
        "encoder.conv_in.weight",
        "decoder.conv_in.weight",
        "first_stage_model.encoder.conv_in.weight",
        "first_stage_model.decoder.conv_in.weight",
    )
    if any(m in key_set for m in vae_markers) or (
        keys and all(k.startswith(("encoder.", "decoder.", "quant_conv.", "post_quant_conv.", "first_stage_model.")) for k in keys)
    ):
        return {
            "role": "vae",
            "label": "VAE",
            "hidden_size": None,
            "layer_count": 0,
            "key_count": len(keys),
        }

    hidden_size, layer_count = _extract_hidden_size_and_layers(items)
    if hidden_size == 768:
        return {
            "role": "te1",
            "label": "CLIP-L (TE1)",
            "hidden_size": 768,
            "layer_count": layer_count,
            "key_count": len(keys),
        }
    if hidden_size == 1280:
        return {
            "role": "te2",
            "label": "CLIP-G (TE2)",
            "hidden_size": 1280,
            "layer_count": layer_count,
            "key_count": len(keys),
        }

    return {
        "role": "unknown",
        "label": "Unknown Module",
        "hidden_size": hidden_size,
        "layer_count": layer_count,
        "key_count": len(keys),
    }


def detect_module_role(path: Path) -> dict[str, Any]:
    _, header = read_safetensors_header(path)
    info = detect_module_role_from_header(header)
    info["filename"] = path.name
    info["path"] = str(path)
    return info



SUPPORTED_SDXL_FAMILIES = ("sdxl", "pony", "illustrious")

_FAMILY_ALIASES: dict[str, str] = {
    "sdxl": "sdxl",
    "standard": "sdxl",
    "standard_sdxl": "sdxl",
    "standard sdxl": "sdxl",
    "sdxl_base": "sdxl",
    "pony": "pony",
    "pdxl": "pony",
    "illustrious": "illustrious",
    "noobai": "illustrious",
    "noob-ai": "illustrious",
    "noob_ai": "illustrious",
    "il": "illustrious",
    "sd15": "sd15",
    "sd1.5": "sd15",
    "sd 1.5": "sd15",
    "sd-1.5": "sd15",
    "flux": "flux_dit",
    "flux_dit": "flux_dit",
    "flux.1": "flux_dit",
    "sd3": "sd3",
    "sd3.5": "sd3",
    "unknown": "unknown",
}

_PONY_TOKENS = (
    "pony",
    "pdxl",
    "realtastic",
    "autismmix",
    "cyberrealistic_pony",
    "cyberrealisticpony",
    "pony_diffusion",
    "ponydiffusion",
)

_ILLUSTRIOUS_TOKENS = (
    "illustrious",
    "noobai",
    "noob-ai",
    "noob_ai",
    "ilxl",
    "-il-",
    "_il_",
)

_SD3_TOKENS = (
    "sd3.5",
    "sd3_",
    "sd3-",
    "stable-diffusion-3",
    "stable_diffusion_3",
)

_FLUX_TOKENS = (
    "flux.1",
    "flux1",
    "flux_",
    "flux-",
    "flux/",
)

_SD15_TOKENS = (
    "sd15",
    "sd1.5",
    "sd-1.5",
    "sd_1.5",
    "sd 1.5",
    "v1-5",
    "v1_5",
    "stable-diffusion-v1",
)

_METADATA_FAMILY_KEYS = (
    "modelspec.architecture",
    "modelspec.title",
    "modelspec.description",
    "ss_base_model_version",
    "ss_sd_model_name",
    "ss_output_name",
    "sd_model_family",
    "base_model",
)


def normalize_model_family(value: Optional[str]) -> str:
    """Normalize a family label to a canonical key, or '' for empty/'auto'."""
    raw = str(value or "").strip().lower()
    if raw in ("", "auto", "automatic"):
        return ""
    if raw in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[raw]
    return ""


def _detect_sdxl_subfamily_from_metadata(metadata: Optional[dict[str, Any]]) -> str:
    """Return 'pony' or 'illustrious' if safetensors metadata identifies an SDXL subfamily, else ''."""
    if not metadata or not isinstance(metadata, dict):
        return ""
    # Prioritize canonical metadata keys first, then fall back to full metadata blob
    prioritized: list[str] = []
    for k in _METADATA_FAMILY_KEYS:
        val = metadata.get(k)
        if val:
            prioritized.append(str(val).lower())
    hay = " ".join(prioritized)
    if not hay:
        try:
            hay = json.dumps(metadata).lower()
        except Exception:
            hay = ""
    if any(tok in hay for tok in _PONY_TOKENS):
        return "pony"
    if any(tok in hay for tok in _ILLUSTRIOUS_TOKENS):
        return "illustrious"
    # Check full metadata blob if prioritized keys didn't have a subfamily marker
    if prioritized:
        try:
            full_blob = json.dumps(metadata).lower()
        except Exception:
            full_blob = ""
        if any(tok in full_blob for tok in _PONY_TOKENS):
            return "pony"
        if any(tok in full_blob for tok in _ILLUSTRIOUS_TOKENS):
            return "illustrious"
    return ""


def _detect_family_from_text(text: str) -> str:
    """Heuristic family detection from filename or metadata text (never prompt text)."""
    low = str(text or "").strip().lower()
    if not low:
        return ""
    # Check explicit non-SDXL markers first
    if re.search(r"(?:^|[^a-z0-9])flux(?:[^a-z0-9]|$)", low) or any(tok in low for tok in _FLUX_TOKENS):
        return "flux_dit"
    if re.search(r"(?:^|[^a-z0-9])sd3(?:.5)?(?:[^a-z0-9]|$)", low) or any(tok in low for tok in _SD3_TOKENS):
        return "sd3"
    if any(tok in low for tok in _PONY_TOKENS):
        return "pony"
    if any(tok in low for tok in _ILLUSTRIOUS_TOKENS):
        return "illustrious"
    if any(tok in low for tok in _SD15_TOKENS):
        return "sd15"
    if "sdxl" in low or "stable-diffusion-xl" in low or "stable_diffusion_xl" in low:
        return "sdxl"
    return ""


def detect_model_family(
    path: Optional[Path | str] = None,
    *,
    filename: str = "",
    metadata: Optional[dict[str, Any]] = None,
    header: Optional[dict[str, Any]] = None,
    manual_override: Optional[str] = None,
) -> dict[str, Any]:
    """Unified checkpoint/model family detector.

    Priority order:
      1. Explicit manual override (when provided and not 'auto'/'')
      2. Safetensors tensor-key architecture (sdxl, sd15, flux_dit, sd3, unknown)
      3. Safetensors metadata (modelspec.*, ss_base_model_version, etc.)
      4. Filename heuristics (pony, illustrious/noobai, sdxl, sd15, flux_dit, sd3)
      5. Default unknown SDXL checkpoints to 'sdxl' (never 'pony').

    Never inspects prompt text.
    """
    # 1. Explicit manual override
    override_norm = normalize_model_family(manual_override)
    if override_norm:
        arch = "sdxl" if override_norm in SUPPORTED_SDXL_FAMILIES else override_norm
        return {
            "family": override_norm,
            "architecture": arch,
            "source": "override",
            "is_sdxl_compatible": override_norm in SUPPORTED_SDXL_FAMILIES,
        }

    resolved_path: Optional[Path] = None
    if path is not None and str(path).strip():
        resolved_path = Path(path)
    effective_name = str(filename or (resolved_path.name if resolved_path else "")).strip()

    # 2. Safetensors tensor-key architecture
    loaded_header = header
    if loaded_header is None and resolved_path is not None and resolved_path.is_file():
        if resolved_path.suffix.lower() == ".safetensors":
            try:
                _, loaded_header = read_safetensors_header(resolved_path)
            except Exception:
                loaded_header = None

    effective_meta: dict[str, Any] = {}
    if isinstance(loaded_header, dict) and isinstance(loaded_header.get("__metadata__"), dict):
        effective_meta.update(loaded_header["__metadata__"])
    if isinstance(metadata, dict):
        effective_meta.update(metadata)

    if isinstance(loaded_header, dict):
        arch_info = detect_architecture_from_header(loaded_header)
        arch = str(arch_info.get("architecture") or "unknown").lower()

        if arch in ("flux_dit", "sd3", "sd15", "unknown"):
            return {
                "family": arch,
                "architecture": arch,
                "source": "header",
                "is_sdxl_compatible": False,
            }

        if arch == "sdxl" or (arch == "lora" and arch_info.get("target_architecture") == "sdxl"):
            # 3. Safetensors metadata subfamily check
            meta_sub = _detect_sdxl_subfamily_from_metadata(effective_meta)
            if meta_sub:
                return {
                    "family": meta_sub,
                    "architecture": arch,
                    "source": "metadata",
                    "is_sdxl_compatible": True,
                }
            # 4. Filename heuristics for SDXL subfamily
            fname_fam = _detect_family_from_text(effective_name)
            if fname_fam in SUPPORTED_SDXL_FAMILIES:
                return {
                    "family": fname_fam,
                    "architecture": arch,
                    "source": "filename",
                    "is_sdxl_compatible": True,
                }
            # 5. Default SDXL checkpoint -> 'sdxl' (never 'pony')
            return {
                "family": "sdxl",
                "architecture": arch,
                "source": "header",
                "is_sdxl_compatible": True,
            }

        # Standalone vae / te1 / te2 / non-sdxl lora
        target = str(arch_info.get("target_architecture") or arch)
        return {
            "family": target if target in ("sdxl", "sd15", "flux_dit", "sd3") else "unknown",
            "architecture": arch,
            "source": "header",
            "is_sdxl_compatible": target == "sdxl",
        }

    # No safetensors header available: check metadata -> filename -> default 'sdxl'
    if effective_meta:
        meta_sub = _detect_sdxl_subfamily_from_metadata(effective_meta)
        if meta_sub:
            return {
                "family": meta_sub,
                "architecture": "sdxl",
                "source": "metadata",
                "is_sdxl_compatible": True,
            }
        try:
            meta_text = " ".join(str(effective_meta.get(k) or "") for k in _METADATA_FAMILY_KEYS)
        except Exception:
            meta_text = ""
        meta_fam = _detect_family_from_text(meta_text)
        if meta_fam:
            return {
                "family": meta_fam,
                "architecture": "sdxl" if meta_fam in SUPPORTED_SDXL_FAMILIES else meta_fam,
                "source": "metadata",
                "is_sdxl_compatible": meta_fam in SUPPORTED_SDXL_FAMILIES,
            }

    fname_fam = _detect_family_from_text(effective_name)
    if fname_fam:
        return {
            "family": fname_fam,
            "architecture": "sdxl" if fname_fam in SUPPORTED_SDXL_FAMILIES else fname_fam,
            "source": "filename",
            "is_sdxl_compatible": fname_fam in SUPPORTED_SDXL_FAMILIES,
        }

    return {
        "family": "sdxl",
        "architecture": "sdxl",
        "source": "default",
        "is_sdxl_compatible": True,
    }


def resolve_clip_skip(
    clip_skip: Any,
    model_family: Optional[str] = None,
    *,
    checkpoint_path: Optional[Path | str] = None,
    filename: str = "",
) -> int:
    """Resolve generation clip_skip ('auto'/None -> 1 for Standard SDXL, 2 for Pony/Illustrious)."""
    raw = "" if clip_skip is None else str(clip_skip).strip().lower()
    if raw in ("", "auto", "automatic", "0"):
        det = detect_model_family(
            path=checkpoint_path,
            filename=filename,
            manual_override=model_family,
        )
        fam = det.get("family", "sdxl")
        return 2 if fam in ("pony", "illustrious") else 1
    try:
        return max(1, int(float(raw)))
    except (TypeError, ValueError):
        return 1


def detect_architecture_from_header(header: dict[str, Any]) -> dict[str, Any]:
    """Detect architecture (sdxl, sd15, lora, vae, te1, te2, dit_unsupported, unknown)."""
    items = _tensor_items(header)
    keys = [k for k, _ in items]
    metadata = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}

    # Check LoRA / DoRA / LoKr
    has_lora_down = any(".lora_down." in k or ".lora_A." in k for k in keys)
    has_lokr = any(".lokr_w1" in k or ".lokr_w2" in k for k in keys)
    has_dora = any(".dora_scale" in k for k in keys)
    if has_lora_down or has_lokr:
        formats: list[str] = []
        if any(k.startswith(("lora_unet_", "lora_te", "lora_te1_", "lora_te2_")) for k in keys):
            formats.append("kohya")
        elif any(".lora_A." in k or k.startswith(("base_model.", "unet.", "text_encoder")) for k in keys):
            formats.append("peft")
        if has_lokr:
            formats.append("lokr")
        if has_dora:
            formats.append("dora")
        if not formats:
            formats.append("kohya")

        # Determine target arch of LoRA
        is_sdxl_lora = any(
            k.startswith("lora_te2_")
            or "text_encoder_2" in k
            or "down_blocks_2" in k and any(
                (v.get("shape") or [0])[-1] == 2048 for k2, v in items if "attn2" in k2 and ("to_k" in k2 or "to_v" in k2)
            )
            for k in keys
        )
        if not is_sdxl_lora:
            # Check cross-attention key dim for SDXL (2048) vs SD1.5 (768)
            for k, v in items:
                if "attn2" in k and ("to_k" in k or "to_v" in k) and (".lora_down." in k or ".lora_A." in k):
                    sh = v.get("shape") or []
                    if len(sh) >= 2 and sh[1] == 2048:
                        is_sdxl_lora = True
                        break
        target_arch = "sdxl" if is_sdxl_lora else "sd15_or_sdxl"
        return {
            "architecture": "lora",
            "target_architecture": target_arch,
            "is_lora": True,
            "lora_format": "+".join(formats),
            "supports_block_sliders": target_arch == "sdxl",
        }

    # Check unsupported DiT / Flux architectures
    if any(k.startswith(("double_blocks.", "single_blocks.", "model.diffusion_model.double_blocks.")) for k in keys):
        return {
            "architecture": "flux_dit",
            "sub_architecture": "flux_dit",
            "target_architecture": "flux_dit",
            "is_lora": False,
            "lora_format": None,
            "supports_block_sliders": False,
        }

    # Check unsupported SD3 / MMDiT architectures
    if any(k.startswith(("joint_blocks.", "model.diffusion_model.joint_blocks.")) for k in keys):
        return {
            "architecture": "sd3",
            "sub_architecture": "sd3",
            "target_architecture": "sd3",
            "is_lora": False,
            "lora_format": None,
            "supports_block_sliders": False,
        }

    # Check SDXL / Pony checkpoint
    has_sdxl_markers = any(
        k.startswith("conditioner.embedders.1.")
        or k.startswith("model.diffusion_model.label_emb.")
        for k in keys
    )
    if not has_sdxl_markers:
        # Check UNet attn2 cross-attention dim == 2048 (SDXL)
        for k, v in items:
            if "model.diffusion_model." in k and "attn2.to_k.weight" in k:
                sh = v.get("shape") or []
                if len(sh) == 2 and sh[1] == 2048:
                    has_sdxl_markers = True
                    break

    if has_sdxl_markers:
        sub_arch = _detect_sdxl_subfamily_from_metadata(metadata) or "sdxl"
        return {
            "architecture": "sdxl",
            "sub_architecture": sub_arch,
            "target_architecture": "sdxl",
            "is_lora": False,
            "lora_format": None,
            "supports_block_sliders": True,
        }

    # Check SD 1.5 checkpoint
    has_sd15_markers = any(k.startswith("cond_stage_model.") for k in keys) or any(
        k.startswith("model.diffusion_model.input_blocks.") for k in keys
    )
    if has_sd15_markers:
        return {
            "architecture": "sd15",
            "sub_architecture": "sd15",
            "target_architecture": "sd15",
            "is_lora": False,
            "lora_format": None,
            "supports_block_sliders": False,
        }

    # Check standalone VAE / TE1 / TE2
    mod = detect_module_role_from_header(header)
    if mod["role"] in {"vae", "te1", "te2"}:
        return {
            "architecture": mod["role"],
            "sub_architecture": mod["label"],
            "target_architecture": mod["role"],
            "is_lora": False,
            "lora_format": None,
            "supports_block_sliders": False,
            "hidden_size": mod.get("hidden_size"),
            "layer_count": mod.get("layer_count"),
        }

    return {
        "architecture": "unknown",
        "sub_architecture": "unknown",
        "target_architecture": "unknown",
        "is_lora": False,
        "lora_format": None,
        "supports_block_sliders": False,
    }


def _extract_trigger_words(metadata: dict[str, Any], limit: int = 20) -> list[dict[str, Any]]:
    raw = metadata.get("ss_tag_frequency")
    if not raw:
        return []
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return []
    if not isinstance(parsed, dict):
        return []
    counts: dict[str, int] = {}
    for bucket in parsed.values():
        if isinstance(bucket, dict):
            for tag, cnt in bucket.items():
                try:
                    counts[str(tag).strip()] = counts.get(str(tag).strip(), 0) + int(cnt)
                except (TypeError, ValueError):
                    pass
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return [{"tag": k, "count": v} for k, v in ranked if k]


def inspect_safetensors(path: Path) -> dict[str, Any]:
    """Return a structured inspection report for any .safetensors file without torch."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    header_len, header = read_safetensors_header(path)
    items = _tensor_items(header)
    arch_info = detect_architecture_from_header(header)
    metadata = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}

    dtype_counts: dict[str, int] = {}
    dtype_bytes: dict[str, int] = {}
    total_params = 0
    fp8_scale_keys = 0
    quantized_keys = 0

    for k, v in items:
        dt = str(v.get("dtype") or "UNKNOWN")
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
        shape = v.get("shape") or []
        elems = 1
        for d in shape:
            elems *= int(d)
        total_params += elems
        bpe = DTYPE_BYTES.get(dt, 2)
        dtype_bytes[dt] = dtype_bytes.get(dt, 0) + elems * bpe
        if dt in ("F8_E4M3", "F8_E5M2") or k.endswith((".scale_weight", ".scale_input", ".weight_scale")):
            fp8_scale_keys += 1
        if any(ind in k for ind in QUANTIZED_INDICATORS):
            quantized_keys += 1

    # Dominant precision
    dominant_dtype = "F16"
    if dtype_bytes:
        dominant_dtype = max(dtype_bytes.items(), key=lambda kv: kv[1])[0]

    wrapped_keys = find_wrapped_keys(header)
    sanitizer_plan = plan_key_changes(header)

    # Parse merge recipes & Kohya training summary
    merge_recipes: dict[str, Any] = {}
    for recipe_key in ("plinth_merge_recipe", "plinth_saved_active_model", "sd_merge_recipe", "sd_merge_models"):
        if recipe_key in metadata:
            raw_val = metadata[recipe_key]
            try:
                merge_recipes[recipe_key] = json.loads(raw_val) if isinstance(raw_val, str) else raw_val
            except Exception:
                merge_recipes[recipe_key] = raw_val

    training_info: dict[str, Any] = {}
    for k in (
        "ss_sd_model_name",
        "ss_network_module",
        "ss_network_dim",
        "ss_network_alpha",
        "ss_epoch",
        "ss_num_epochs",
        "ss_learning_rate",
        "ss_unet_lr",
        "ss_text_encoder_lr",
        "ss_resolution",
        "ss_clip_skip",
        "ss_output_name",
        "modelspec.title",
        "modelspec.architecture",
        "modelspec.prediction_type",
    ):
        if k in metadata:
            training_info[k] = metadata[k]

    fam_info = detect_model_family(path=path, header=header)
    return {
        "path": str(path),
        "filename": path.name,
        "file_size_bytes": path.stat().st_size,
        "header_bytes": header_len,
        "tensor_count": len(items),
        "total_params": total_params,
        "dominant_dtype": dominant_dtype,
        "dtype_breakdown": [
            {"dtype": dt, "tensors": dtype_counts[dt], "bytes": dtype_bytes.get(dt, 0)}
            for dt in sorted(dtype_counts.keys())
        ],
        **arch_info,
        "model_family": fam_info["family"],
        "family_source": fam_info["source"],
        "is_sdxl_compatible": fam_info["is_sdxl_compatible"],
        "fp8_scale_keys": fp8_scale_keys,
        "quantized_keys": quantized_keys,
        "wrapped_keys_count": len(wrapped_keys),
        "sanitizer_changes_count": len(sanitizer_plan),
        "metadata_key_count": len(metadata),
        "metadata": metadata,
        "merge_recipes": merge_recipes,
        "training_info": training_info,
        "trigger_words": _extract_trigger_words(metadata),
    }


def _strip_known_prefixes(key: str, prefixes: tuple[str, ...]) -> str:
    for p in prefixes:
        if key.startswith(p):
            return key[len(p):]
    return key


def _hf_te2_to_openclip(rest: str) -> Optional[str]:
    """Map HuggingFace CLIPTextModel key (relative to model root) to OpenCLIP key."""
    r = rest
    if r.startswith("text_model."):
        r = r[len("text_model."):]
    if r == "embeddings.token_embedding.weight":
        return "token_embedding.weight"
    if r == "embeddings.position_embedding.weight":
        return "positional_embedding"
    if r == "final_layer_norm.weight":
        return "ln_final.weight"
    if r == "final_layer_norm.bias":
        return "ln_final.bias"
    if r == "text_projection.weight":
        return "text_projection"
    m = re.match(r"encoder\.layers\.(\d+)\.(.+)", r)
    if m:
        idx, sub = m.group(1), m.group(2)
        base = f"transformer.resblocks.{idx}."
        direct = {
            "layer_norm1.weight": "ln_1.weight",
            "layer_norm1.bias": "ln_1.bias",
            "layer_norm2.weight": "ln_2.weight",
            "layer_norm2.bias": "ln_2.bias",
            "mlp.fc1.weight": "mlp.c_fc.weight",
            "mlp.fc1.bias": "mlp.c_fc.bias",
            "mlp.fc2.weight": "mlp.c_proj.weight",
            "mlp.fc2.bias": "mlp.c_proj.bias",
            "self_attn.out_proj.weight": "attn.out_proj.weight",
            "self_attn.out_proj.bias": "attn.out_proj.bias",
        }
        if sub in direct:
            return base + direct[sub]
    return None


def remap_override_keys(
    module_header: dict[str, Any],
    role: str,
    checkpoint_header: dict[str, Any],
    checkpoint_arch: str = "sdxl",
) -> dict[str, Any]:
    """Plan key remapping and shape verification for baking a standalone VAE/TE1/TE2 into a checkpoint.

    Returns:
        {
          "role": role,
          "target_prefix": str,
          "mapping": {src_key: dst_key},
          "replaced_keys": [dst_key, ...],
          "added_keys": [dst_key, ...],
          "skipped_keys": [src_key, ...],
          "shape_mismatches": [{"src_key": ..., "dst_key": ..., "src_shape": ..., "dst_shape": ...}],
        }
    """
    ckpt_items = dict(_tensor_items(checkpoint_header))
    mod_items = _tensor_items(module_header)

    if role == "vae":
        target_prefix = "first_stage_model."
        strip_prefixes = ("first_stage_model.", "vae.")
    elif role == "te1":
        if checkpoint_arch == "sd15":
            target_prefix = "cond_stage_model.transformer."
        else:
            target_prefix = "conditioner.embedders.0.transformer."
        strip_prefixes = (
            "conditioner.embedders.0.transformer.",
            "cond_stage_model.transformer.",
            "text_encoder.",
            "transformer.",
        )
    elif role == "te2":
        # Check whether the checkpoint uses OpenCLIP (conditioner.embedders.1.model.*)
        # or HF (conditioner.embedders.1.transformer.*)
        uses_openclip = any(k.startswith("conditioner.embedders.1.model.") for k in ckpt_items)
        target_prefix = (
            "conditioner.embedders.1.model." if uses_openclip else "conditioner.embedders.1.transformer."
        )
        strip_prefixes = (
            "conditioner.embedders.1.model.",
            "conditioner.embedders.1.transformer.",
            "text_encoder_2.",
        )
    else:
        raise ValueError(f"Unsupported module role for override remapping: {role}")

    mapping: dict[str, str] = {}
    replaced_keys: list[str] = []
    added_keys: list[str] = []
    skipped_keys: list[str] = []
    shape_mismatches: list[dict[str, Any]] = []

    for src_key, meta in mod_items:
        rest = _strip_known_prefixes(src_key, strip_prefixes)
        if role == "te1" and not rest.startswith("text_model."):
            if rest.startswith(("embeddings.", "encoder.", "final_layer_norm.")):
                rest = "text_model." + rest

        candidate = target_prefix + rest

        # For TE2 OpenCLIP checkpoints, also try HF -> OpenCLIP translation if needed
        if role == "te2" and target_prefix.endswith(".model.") and candidate not in ckpt_items:
            converted = _hf_te2_to_openclip(rest)
            if converted is not None:
                candidate = target_prefix + converted

        # Also tolerate .wrapped. in checkpoint
        if candidate not in ckpt_items and "token_embedding.weight" in candidate:
            wrapped_cand = candidate.replace("token_embedding.weight", "token_embedding.wrapped.weight")
            if wrapped_cand in ckpt_items:
                candidate = wrapped_cand

        if candidate in ckpt_items:
            src_shape = list(meta.get("shape") or [])
            dst_shape = list(ckpt_items[candidate].get("shape") or [])
            if src_shape != dst_shape:
                shape_mismatches.append({
                    "src_key": src_key,
                    "dst_key": candidate,
                    "src_shape": src_shape,
                    "dst_shape": dst_shape,
                })
                skipped_keys.append(src_key)
                continue
            mapping[src_key] = candidate
            replaced_keys.append(candidate)
        else:
            # Allow adding non-conflicting keys for the component if they belong cleanly
            if role == "vae" and rest.startswith(("encoder.", "decoder.", "quant_conv.", "post_quant_conv.")):
                mapping[src_key] = candidate
                added_keys.append(candidate)
            elif role in {"te1", "te2"} and not rest.startswith("logit_scale"):
                mapping[src_key] = candidate
                added_keys.append(candidate)
            else:
                skipped_keys.append(src_key)

    return {
        "role": role,
        "target_prefix": target_prefix,
        "mapping": mapping,
        "replaced_keys": replaced_keys,
        "added_keys": added_keys,
        "skipped_keys": skipped_keys,
        "shape_mismatches": shape_mismatches,
    }


def clear_safetensors_metadata(src_path: Path, dst_path: Path) -> dict[str, Any]:
    """Stream-copy a safetensors file with empty __metadata__ via atomic .part rename (never in-place)."""
    src_path = Path(src_path).resolve()
    dst_path = Path(dst_path).resolve()
    if src_path == dst_path:
        raise ValueError("Output path must differ from source path (clear-metadata never overwrites in place).")

    header_len, header = read_safetensors_header(src_path)
    removed_keys = len(header.get("__metadata__", {})) if isinstance(header.get("__metadata__"), dict) else 0
    clean_header = {k: v for k, v in header.items() if k != "__metadata__"}
    new_header_bytes = json.dumps(clean_header, separators=(",", ":")).encode("utf-8")

    src_data_offset = 8 + header_len
    src_size = src_path.stat().st_size
    payload_bytes = src_size - src_data_offset
    if payload_bytes < 0:
        raise ValueError(f"Corrupt safetensors file (negative payload size): {src_path}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dst_path.parent / f".{dst_path.name}.{uuid.uuid4().hex[:8]}.part"
    try:
        with open(src_path, "rb") as fin, open(part_path, "wb") as fout:
            fout.write(struct.pack("<Q", len(new_header_bytes)))
            fout.write(new_header_bytes)
            fin.seek(src_data_offset)
            remaining = payload_bytes
            while remaining > 0:
                chunk = fin.read(min(CHUNK_SIZE, remaining))
                if not chunk:
                    raise IOError("Unexpected EOF while copying safetensors payload")
                fout.write(chunk)
                remaining -= len(chunk)
            fout.flush()
            os.fsync(fout.fileno())

        expected_size = 8 + len(new_header_bytes) + payload_bytes
        actual_size = part_path.stat().st_size
        if actual_size != expected_size:
            raise IOError(f"Size mismatch after copy: expected {expected_size}, got {actual_size}")

        os.replace(part_path, dst_path)
    except Exception:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise

    return {
        "source": str(src_path),
        "output": str(dst_path),
        "removed_metadata_keys": removed_keys,
        "output_size_bytes": dst_path.stat().st_size,
    }
