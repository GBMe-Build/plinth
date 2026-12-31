"""Plinth Native SDXL/Pony LoRA Training Worker (L40S-optimized PyTorch + diffusers).

Spawned as a subprocess in the GPU Python environment (never bloats Plinth's web venv).
Emits structured single-line JSON telemetry prefixed with 'PLINTH_EVENT:' on stdout.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import random
import re
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

# Ensure Plinth repo root and native_extras are importable without touching Kohya's pinned packages
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_EXTRAS = os.environ.get("PLINTH_NATIVE_EXTRAS", "/workspace/plinth/native_extras")
if _EXTRAS and os.path.isdir(_EXTRAS) and _EXTRAS not in sys.path:
    sys.path.insert(0, _EXTRAS)

from PIL import Image, ImageOps

from app.services.lora_key_compat import canonical_lora_key
from app.services.train_helpers import (
    DEFAULT_CACHED_CAPTION_VARIANTS,
    FaceSimilarityScorer,
    LoRAWeightEMA,
    add_ip_noise_gamma,
    build_face_loss_mask,
    build_lora_safetensors_metadata,
    ZeroVramDpoReference,
    compute_diffusion_dpo_loss,
    compute_huber_c_for_timesteps,
    compute_latent_cache_key,
    compute_pseudo_huber_loss,
    compute_sdxl_time_ids,
    cosine_similarity,
    describe_face_detection_backend,
    detect_face_boxes_for_training,
    infer_lora_dim_alpha_from_state,
    load_kohya_lora_safetensors,
    load_starting_lora_into_modules,
    mix_replay_schedule,
    pad_prompt_embeds_batch,
    select_recommended_best_epoch,
    strip_inner_chunk_bos_eos,
)


def clear_frozen_te_grads(te_params: list[Any]) -> None:
    """Drop any pending gradients on frozen TE LoRA params, leaving optimizer groups intact.

    The TE params must stay in ``optimizer.param_groups`` so ``optimizer.state_dict()`` can
    map every entry of ``optimizer.state`` back to a parameter. With ``grad=None`` the
    optimizer step skips them, even once the text encoders have been offloaded to CPU.
    """
    for p in te_params:
        p.grad = None


def emit_event(payload: dict[str, Any]) -> None:
    """Emit a single-line structured JSON event for native_trainer.py."""
    print("PLINTH_EVENT:" + json.dumps(payload, ensure_ascii=False), flush=True)


def log_line(msg: str) -> None:
    print(f"[Plinth Native] {msg}", flush=True)


def snap_to_64(value: int, min_val: int = 256, max_val: int = 2048) -> int:
    clamped = max(min_val, min(max_val, int(value)))
    snapped = int(round(clamped / 64.0) * 64)
    return max(min_val, min(max_val, snapped))


def compute_bucket_size(
    img_w: int,
    img_h: int,
    target_w: int,
    target_h: int,
    enable_bucket: bool,
    max_bucket_area: int = 0,
    bucket_no_upscale: bool = True,
) -> tuple[int, int]:
    """Compute snap_to_64 bucket dimensions preserving aspect ratio, respecting max_bucket_area and bucket_no_upscale."""
    base_w = snap_to_64(target_w)
    base_h = snap_to_64(target_h)
    if not enable_bucket or img_w <= 0 or img_h <= 0:
        bw, bh = base_w, base_h
        if max_bucket_area > 0 and bw * bh > max_bucket_area:
            aspect = float(bw) / float(max(1, bh))
            bw = snap_to_64(int(math.floor(math.sqrt(max_bucket_area * aspect) / 64.0) * 64))
            bh = snap_to_64(int(math.floor(math.sqrt(max_bucket_area / aspect) / 64.0) * 64))
            while bw * bh > max_bucket_area and (bw > 256 or bh > 256):
                if bw >= bh and bw > 256:
                    bw -= 64
                elif bh > 256:
                    bh -= 64
                else:
                    break
        return bw, bh
    target_area = float(base_w * base_h)
    if max_bucket_area > 0:
        target_area = min(target_area, float(max_bucket_area))
    if bucket_no_upscale:
        target_area = min(target_area, float(img_w * img_h))
    aspect = float(img_w) / float(img_h)
    bw = snap_to_64(int(round(math.sqrt(target_area * aspect))))
    bh = snap_to_64(int(round(math.sqrt(target_area / aspect))))
    if bucket_no_upscale:
        max_w = max(256, (int(img_w) // 64) * 64) if img_w >= 256 else 256
        max_h = max(256, (int(img_h) // 64) * 64) if img_h >= 256 else 256
        bw = min(bw, max_w)
        bh = min(bh, max_h)
    if max_bucket_area > 0:
        while bw * bh > max_bucket_area and (bw > 256 or bh > 256):
            if bw >= bh and bw > 256:
                bw -= 64
            elif bh > 256:
                bh -= 64
            else:
                break
    return bw, bh


def _resolve_vram_tier(vram_gb: float) -> dict[str, Any]:
    """Unified VRAM tier profile matching app.services.gpu.get_memory_profile."""
    try:
        from app.services.gpu import get_memory_profile
        return get_memory_profile(vram_gb)
    except Exception:
        pass
    if vram_gb >= 40.0:
        return {
            "tier": "high_vram",
            "train_batch_size": 2,
            "grad_accum_steps": 1,
            "optimizer_type": "adamw_fused",
            "gradient_checkpointing": False,
            "vae_encode_batch": 4,
            "preview_vae_dtype": "fp32",
            "max_bucket_area": 0,
            "freeze_te_default": False,
        }
    if vram_gb >= 20.0:
        return {
            "tier": "standard_24gb",
            "train_batch_size": 1,
            "grad_accum_steps": 2,
            "optimizer_type": "adamw8bit",
            "gradient_checkpointing": True,
            "vae_encode_batch": 4,
            "preview_vae_dtype": "fp32",
            "max_bucket_area": 0,
            "freeze_te_default": False,
        }
    if vram_gb >= 15.0:
        return {
            "tier": "mid_16gb",
            "train_batch_size": 1,
            "grad_accum_steps": 2,
            "optimizer_type": "adamw8bit",
            "gradient_checkpointing": True,
            "vae_encode_batch": 2,
            "preview_vae_dtype": "bf16",
            "max_bucket_area": 1024 * 1024,
            "freeze_te_default": False,
        }
    return {
        "tier": "low_12gb_or_dev",
        "train_batch_size": 1,
        "grad_accum_steps": 2,
        "optimizer_type": "adafactor",
        "gradient_checkpointing": True,
        "vae_encode_batch": 2,
        "preview_vae_dtype": "bf16",
        "max_bucket_area": 1024 * 1024,
        "freeze_te_default": True,
    }


def augment_caption(
    caption: str,
    keep_tokens: int = 1,
    shuffle_tags: bool = False,
    tag_dropout_rate: float = 0.0,
    caption_dropout_rate: float = 0.0,
    rng: Optional[random.Random] = None,
) -> str:
    """Apply keep_tokens-safe tag shuffling, per-tag dropout, and full caption dropout."""
    r = rng or random
    text = (caption or "").strip()
    if not text:
        return ""
    if caption_dropout_rate > 0.0 and r.random() < caption_dropout_rate:
        return ""
    if not shuffle_tags and tag_dropout_rate <= 0.0:
        return text

    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) <= max(1, keep_tokens):
        return text

    kt = max(0, min(keep_tokens, len(parts)))
    head = parts[:kt]
    tail = parts[kt:]

    if tag_dropout_rate > 0.0 and tail:
        kept_tail = [t for t in tail if r.random() >= tag_dropout_rate]
        tail = kept_tail if kept_tail else tail[:1]

    if shuffle_tags and len(tail) > 1:
        r.shuffle(tail)

    return ", ".join(head + tail)


_RESNET_SUBKEY_TO_SGM = {
    "conv1": "in_layers.2",
    "conv2": "out_layers.3",
    "time_emb_proj": "emb_layers.1",
    "conv_shortcut": "skip_connection",
}


def diffusers_unet_name_to_kohya_sdxl(full_name: str, layers_per_block: int = 2) -> str:
    """Map a Diffusers SDXL UNet module path to the standard Kohya/SGM SDXL module path.

    Example: "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q"
          -> "input_blocks.4.1.transformer_blocks.0.attn1.to_q"

    Forge / A1111 / ComfyUI expect Kohya/SGM block names (input_blocks / middle_block /
    output_blocks). Diffusers accepts both. Names outside a down/mid/up block (e.g. conv_in)
    are returned unchanged.
    """
    parts = str(full_name).split(".")
    stride = int(layers_per_block) + 1

    def _rest(rest_parts: list[str], is_resnet: bool) -> str:
        if is_resnet and rest_parts and rest_parts[0] in _RESNET_SUBKEY_TO_SGM:
            return ".".join([_RESNET_SUBKEY_TO_SGM[rest_parts[0]]] + rest_parts[1:])
        return ".".join(rest_parts)

    try:
        head = parts[0]
        if head == "down_blocks" and len(parts) >= 3:
            block_id, kind = int(parts[1]), parts[2]
            if kind == "downsamplers" and len(parts) >= 4:
                i = (block_id + 1) * stride
                tail = parts[4:]
                if tail and tail[0] == "conv":
                    tail = ["op"] + tail[1:]
                return ".".join(["input_blocks", str(i), "0"] + tail)
            if kind in ("resnets", "attentions") and len(parts) >= 4:
                layer_id = int(parts[3])
                i = block_id * stride + layer_id + 1
                inner = "0" if kind == "resnets" else "1"
                rest = _rest(parts[4:], kind == "resnets")
                return ".".join(["input_blocks", str(i), inner] + ([rest] if rest else []))
        elif head == "mid_block" and len(parts) >= 3:
            kind, sub = parts[1], int(parts[2])
            if kind == "resnets":
                inner = "0" if sub == 0 else "2"
                rest = _rest(parts[3:], True)
            elif kind == "attentions":
                inner = "1"
                rest = _rest(parts[3:], False)
            else:
                return full_name
            return ".".join(["middle_block", inner] + ([rest] if rest else []))
        elif head == "up_blocks" and len(parts) >= 3:
            block_id, kind = int(parts[1]), parts[2]
            if kind == "upsamplers" and len(parts) >= 4:
                i = block_id * stride + int(layers_per_block)
                return ".".join(["output_blocks", str(i), "2"] + parts[4:])
            if kind in ("resnets", "attentions") and len(parts) >= 4:
                layer_id = int(parts[3])
                i = block_id * stride + layer_id
                inner = "0" if kind == "resnets" else "1"
                rest = _rest(parts[4:], kind == "resnets")
                return ".".join(["output_blocks", str(i), inner] + ([rest] if rest else []))
    except (ValueError, IndexError):
        return full_name
    return full_name


def _file_fingerprint(path: str) -> str:
    if not path:
        return "none"
    p = Path(path)
    if not p.is_file():
        return p.name
    st = p.stat()
    return f"{p.name}:{st.st_size}:{int(st.st_mtime)}"


def _save_safetensors_atomic(
    tensors: dict[str, Any],
    metadata: dict[str, str],
    dest_path: Path,
) -> None:
    from safetensors.torch import save_file

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f".{dest_path.name}.part")
    save_file(tensors, str(part_path), metadata=metadata)
    part_path.replace(dest_path)



# ---------------------------------------------------------------------------
# Phase C2: Goal-Specialized Block Multipliers, Multi-Stage Timelines & Samples
# ---------------------------------------------------------------------------

_ROUTINE_BLOCK_MULTS: dict[str, dict[str, float]] = {
    # Uniform 1.0x across ALL UNet blocks for straightforward, reliable facial likeness
    "person": {},
    "detail": {
        "BASE": 0.10, "IN00": 0.10, "IN01": 0.10, "IN02": 0.10,
        "IN03": 0.10, "IN04": 0.10, "IN05": 0.10, "IN06": 0.10,
        "IN07": 0.15, "IN08": 0.15, "MID": 0.15,
        "OUT00": 0.45, "OUT01": 0.45,
        "OUT02": 0.75, "OUT03": 0.75, "OUT04": 0.75,
        "OUT05": 1.00, "OUT06": 1.00, "OUT07": 1.00, "OUT08": 1.00,
    },
    "pose": {
        "BASE": 0.85, "IN00": 0.85, "IN01": 0.85, "IN02": 0.85,
        "IN03": 1.00, "IN04": 1.00, "IN05": 1.00, "IN06": 1.00,
        "IN07": 0.60, "IN08": 0.60, "MID": 0.60,
        "OUT00": 0.25, "OUT01": 0.25, "OUT02": 0.25, "OUT03": 0.25,
        "OUT04": 0.25, "OUT05": 0.25, "OUT06": 0.25, "OUT07": 0.25, "OUT08": 0.25,
    },
    "style": {
        "BASE": 0.20, "IN00": 0.20, "IN01": 0.20, "IN02": 0.20,
        "IN03": 0.20, "IN04": 0.20, "IN05": 0.20, "IN06": 0.20,
        "IN07": 0.35, "IN08": 0.35, "MID": 0.35,
        "OUT00": 0.35, "OUT01": 0.35,
        "OUT02": 1.00, "OUT03": 1.00, "OUT04": 1.00, "OUT05": 1.00,
        "OUT06": 1.00, "OUT07": 1.00, "OUT08": 1.00,
    },
    "standard": {},
}

_PERSON_POLISH_BLOCKS = {"OUT01", "OUT06", "OUT07", "OUT08"}


def _resolve_epoch_stage(
    routine: str,
    epoch: int,
    total_epochs: int,
    base_tag_drop: float,
    base_cap_drop: float,
    base_shuffle: bool,
    has_te: bool,
    te_freeze_ratio: float = 0.0,
) -> dict[str, Any]:
    """Return active stage config for the given epoch & routine."""
    if routine == "person":
        freeze_te = False
        stage_name = "Identity & Likeness"
        if has_te and te_freeze_ratio > 0.0 and total_epochs > 1:
            freeze_after = max(1, int(math.floor(total_epochs * min(1.0, te_freeze_ratio))))
            if epoch <= freeze_after:
                stage_name = "Stage 1 · Identity & TE Active"
                freeze_te = False
            else:
                stage_name = "Stage 2 · TE Frozen & Offloaded"
                freeze_te = True
        elif not has_te:
            freeze_te = True
            stage_name = "Identity & Likeness (TE Cached)"
        return {
            "name": stage_name,
            "freeze_te": freeze_te,
            "polish_mult": 1.0,
            "tag_dropout": base_tag_drop,
            "caption_dropout": base_cap_drop,
            "shuffle_tags": base_shuffle,
        }

    if routine == "detail":
        if epoch <= 1:
            return {
                "name": "Stage 1 · Detail Anchor",
                "freeze_te": False,
                "polish_mult": 1.0,
                "tag_dropout": base_tag_drop,
                "caption_dropout": base_cap_drop,
                "shuffle_tags": base_shuffle,
            }
        return {
            "name": "Stage 2 · Fine Texture Polish (TE Frozen)" if has_te else "Stage 2 · Fine Texture Polish",
            "freeze_te": True,
            "polish_mult": 1.0,
            "tag_dropout": base_tag_drop,
            "caption_dropout": base_cap_drop,
            "shuffle_tags": base_shuffle,
        }

    if routine == "pose":
        return {
            "name": "Pose & Composition",
            "freeze_te": False,
            "polish_mult": 1.0,
            "tag_dropout": base_tag_drop,
            "caption_dropout": base_cap_drop,
            "shuffle_tags": base_shuffle,
        }

    if routine == "style":
        half = max(1, total_epochs // 2)
        if epoch <= half:
            return {
                "name": "Stage 1 · Style & Palette",
                "freeze_te": False,
                "polish_mult": 1.0,
                "tag_dropout": base_tag_drop,
                "caption_dropout": max(base_cap_drop, 0.12),
                "shuffle_tags": base_shuffle,
            }
        return {
            "name": "Stage 2 · Rendering Lock (TE Frozen)" if has_te else "Stage 2 · Rendering Lock",
            "freeze_te": True,
            "polish_mult": 1.0,
            "tag_dropout": base_tag_drop,
            "caption_dropout": max(base_cap_drop, 0.12),
            "shuffle_tags": base_shuffle,
        }

    return {
        "name": "Standard Training",
        "freeze_te": False,
        "polish_mult": 1.0,
        "tag_dropout": base_tag_drop,
        "caption_dropout": base_cap_drop,
        "shuffle_tags": base_shuffle,
    }


def _parse_sample_prompt(
    raw: str,
    default_w: int,
    default_h: int,
    default_seed: int,
) -> dict[str, Any]:
    """Parse a Kohya-style sample prompt line with optional --n --w --h --s --l --d flags."""
    text = (raw or "").strip()
    neg = "score_6, score_5, score_4, worst quality, low quality, blurry, deformed, bad anatomy"
    w = snap_to_64(default_w, 512, 1536)
    h = snap_to_64(default_h, 512, 1536)
    steps = 20
    cfg_scale = 6.0
    seed_val = default_seed

    # Extract --n negative prompt (runs up to next --<flag> or end)
    m_neg = re.search(r"\s--n\s+(.*?)(?=\s--[a-zA-Z]\b|$)", text)
    if m_neg:
        neg = m_neg.group(1).strip()
        text = (text[: m_neg.start()] + text[m_neg.end() :]).strip()

    def _pop_num(flag: str, cur: float, is_int: bool = True) -> float:
        nonlocal text
        m = re.search(rf"\s--{flag}\s+(-?\d+(?:\.\d+)?)", text)
        if not m:
            return cur
        val = float(m.group(1))
        text = (text[: m.start()] + text[m.end() :]).strip()
        return int(round(val)) if is_int else val

    w = snap_to_64(int(_pop_num("w", w, True)), 512, 1536)
    h = snap_to_64(int(_pop_num("h", h, True)), 512, 1536)
    steps = max(8, min(35, int(_pop_num("s", steps, True))))
    cfg_scale = max(1.0, min(15.0, float(_pop_num("l", cfg_scale, False))))
    seed_val = int(_pop_num("d", seed_val, True))
    if seed_val < 0:
        seed_val = default_seed

    # Remove any other stray --flags
    text = re.sub(r"\s--[a-zA-Z]+(?:\s+\S+)?", "", text).strip()
    return {
        "prompt": text,
        "negative_prompt": neg,
        "width": w,
        "height": h,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "seed": seed_val,
    }


def run_training(cfg: dict[str, Any]) -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import (
        AutoencoderKL,
        DDPMScheduler,
        EulerAncestralDiscreteScheduler,
        StableDiffusionXLPipeline,
    )
    from diffusers.models.attention_processor import AttnProcessor2_0

    # Silence harmless >77 token warnings (we chunk up to 225 tokens cleanly in encode_prompt_batch)
    logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
    try:
        import transformers
        transformers.utils.logging.set_verbosity_error()
    except Exception:
        pass

    try:
        from app.services.merge_catalog import classify_sdxl_key
    except Exception:
        def classify_sdxl_key(_k: str) -> str:  # type: ignore[misc]
            return "OTHER"

    # ------------------------------------------------------------------
    # Graceful Stop Early signal + stop-flag handling
    # ------------------------------------------------------------------
    stop_requested = {"flag": False}
    stop_flag_path = Path(cfg["stop_flag_path"]) if cfg.get("stop_flag_path") else None

    def _on_stop_signal(signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True

    signal.signal(signal.SIGUSR1, _on_stop_signal)
    signal.signal(signal.SIGTERM, _on_stop_signal)

    def should_stop() -> bool:
        if stop_requested["flag"]:
            return True
        if stop_flag_path and stop_flag_path.exists():
            stop_requested["flag"] = True
            return True
        return False

    # ------------------------------------------------------------------
    # 1. CUDA & L40S Speed Configuration
    # ------------------------------------------------------------------
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Plinth Native training.")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    props = torch.cuda.get_device_properties(0)
    vram_total_gb = props.total_memory / (1024 ** 3)
    gpu_name = props.name
    log_line(f"GPU: {gpu_name} ({vram_total_gb:.1f} GB VRAM) · TF32 + cuDNN benchmark + Fused SDPA enabled")

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Unified VRAM tier resolution (explicit cfg values override detected tier defaults)
    tier_profile = _resolve_vram_tier(vram_total_gb)
    raw_gc = cfg.get("gradient_checkpointing", "auto")
    gc_mode = str(raw_gc).strip().lower()
    # Optional preference_manifest.json (Hybrid Diffusion-DPO + SFT Anchor training)
    pref_manifest_path_str = str(cfg.get("preference_manifest_path") or "").strip()
    pref_manifest: Optional[dict[str, Any]] = None
    pref_manifest_hash = ""
    pref_mode = ""
    pref_starting_lora_path = ""
    pref_starting_state: Optional[dict[str, Any]] = None
    pref_dpo_pairs: list[dict[str, Any]] = []
    pref_replay_dir = ""
    pref_replay_ratio = 0.0
    if pref_manifest_path_str and Path(pref_manifest_path_str).is_file():
        pref_manifest = json.loads(Path(pref_manifest_path_str).read_text(encoding="utf-8"))
        pref_manifest_hash = str(pref_manifest.get("manifest_hash") or "")
        pref_mode = str(pref_manifest.get("mode") or "new").strip().lower()
        pref_starting_lora_path = str(pref_manifest.get("starting_lora_path") or "").strip()
        pref_dpo_pairs = list(pref_manifest.get("pairs") or [])
        pref_replay_dir = str(pref_manifest.get("replay_cropped_dir") or "").strip()
        pref_replay_ratio = float(pref_manifest.get("replay_ratio") or 0.0)
        if pref_starting_lora_path and Path(pref_starting_lora_path).is_file():
            pref_starting_state, _ = load_kohya_lora_safetensors(Path(pref_starting_lora_path))
            inh_dim, inh_alpha = infer_lora_dim_alpha_from_state(pref_starting_state)
            if inh_dim is not None:
                cfg["network_dim"] = inh_dim
            if inh_alpha is not None:
                cfg["network_alpha"] = inh_alpha
            # Always reset optimizer & scheduler when continuing from an exported .safetensors
            cfg["resume_from"] = ""
            log_line(
                f"Preference Mode (b) Continue: loaded {Path(pref_starting_lora_path).name} "
                f"(inherited dim={cfg.get('network_dim')}, alpha={cfg.get('network_alpha')}; fresh optimizer/scheduler)"
            )
        # Keep train_te = False whenever DPO is active or in Mode (b) Continue
        if pref_dpo_pairs or pref_mode == "continue":
            cfg["text_encoder_lr"] = 0.0

    output_slug = str(cfg.get("output_name") or (pref_manifest.get("output_name") if pref_manifest else "") or cfg.get("slug") or "lora").strip()
    train_te = float(cfg.get("text_encoder_lr", 0.0)) > 0.0
    if isinstance(raw_gc, bool):
        use_grad_ckpt = raw_gc
    elif gc_mode == "on":
        use_grad_ckpt = True
    elif gc_mode == "off":
        use_grad_ckpt = False
    else:
        use_grad_ckpt = bool(tier_profile.get("gradient_checkpointing", vram_total_gb < 40.0))

    vae_encode_batch = max(1, int(cfg.get("vae_encode_batch") or tier_profile.get("vae_encode_batch", 4)))
    preview_vae_dtype_name = str(
        cfg.get("preview_vae_dtype") or tier_profile.get("preview_vae_dtype", "fp32")
    ).strip().lower()
    preview_vae_dtype = torch.float32 if preview_vae_dtype_name in ("fp32", "float32") else torch.bfloat16
    max_bucket_area = (
        int(cfg["max_bucket_area"])
        if cfg.get("max_bucket_area") is not None
        else int(tier_profile.get("max_bucket_area", 0))
    )

    log_line(
        f"VRAM tier: {cfg.get('vram_tier') or tier_profile.get('tier')} · "
        f"Gradient checkpointing: {'ON' if use_grad_ckpt else 'OFF'} "
        f"(mode={gc_mode}, train_te={train_te}, vae_bs={vae_encode_batch}, "
        f"preview_vae={preview_vae_dtype_name}, max_bucket_area={max_bucket_area or 'unlimited'})"
    )
    log_line(describe_face_detection_backend()["summary"])

    # ------------------------------------------------------------------
    # 2. Discover Dataset Images & Captions
    # ------------------------------------------------------------------
    subset_dir = Path(cfg["subset_dir"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = str(cfg["slug"])
    model_family = str(cfg.get("model_family") or "sdxl").lower()
    # Kohya sd-scripts uses penultimate hidden_states[-2] uniformly across all SDXL-architecture families.
    clip_skip = 2

    target_w = int(cfg.get("resolution_width", 832))
    target_h = int(cfg.get("resolution_height", 1152))
    enable_bucket = bool(cfg.get("enable_bucket", True))
    bucket_no_upscale = bool(cfg.get("bucket_no_upscale", True))
    repeats = max(1, int(cfg.get("repeats", 10)))
    epochs = max(1, int(cfg.get("epochs", 10)))
    max_train_steps = max(0, int(cfg.get("max_train_steps") or 0))
    raw_sample_weights = cfg.get("sample_weights") or {}
    sample_weights: dict[str, float] = {
        str(k): max(0.01, float(v))
        for k, v in raw_sample_weights.items()
    } if isinstance(raw_sample_weights, dict) else {}
    batch_size = max(1, int(cfg.get("batch_size") or tier_profile.get("train_batch_size", 1)))
    grad_accum_steps = max(1, int(cfg.get("grad_accum_steps") or tier_profile.get("grad_accum_steps", 1)))
    save_every = max(1, int(cfg.get("save_every_n_epochs", 1)))
    keep_tokens = int(cfg.get("keep_tokens", 1))
    shuffle_tags = bool(cfg.get("shuffle_tags", False))
    tag_dropout_rate = (
        float(cfg["caption_tag_dropout_rate"])
        if cfg.get("caption_tag_dropout_rate") is not None
        else float(cfg.get("tag_dropout_rate", 0.0))
    )
    caption_dropout_rate = float(cfg.get("caption_dropout_rate", 0.05))
    min_snr_gamma = float(cfg.get("min_snr_gamma", 5.0))
    noise_offset = float(cfg.get("noise_offset", 0.0))
    training_goal = str(cfg.get("training_goal") or "person").strip().lower()
    training_routine = str(cfg.get("training_routine") or "").strip().lower()
    if training_routine not in _ROUTINE_BLOCK_MULTS:
        training_routine = training_goal if training_goal in _ROUTINE_BLOCK_MULTS else "standard"
    raw_loss_type = str(cfg.get("loss_type") or "").strip().lower()
    loss_type = (
        raw_loss_type
        if raw_loss_type in ("mse", "huber")
        else ("huber" if training_routine in ("person", "detail") else "mse")
    )
    huber_schedule = str(cfg.get("huber_schedule") or "snr").strip().lower()
    huber_c = max(1e-4, float(cfg.get("huber_c", 0.1) or 0.1))
    ip_noise_gamma = max(
        0.0,
        float(
            cfg["ip_noise_gamma"]
            if cfg.get("ip_noise_gamma") is not None
            else (0.05 if training_goal == "person" else 0.0)
        ),
    )
    flip_aug = bool(cfg.get("flip_aug", False))
    network_dropout = max(0.0, min(0.5, float(cfg.get("network_dropout", 0.0) or 0.0)))
    enable_face_loss_mask = bool(
        cfg["enable_face_loss_mask"]
        if cfg.get("enable_face_loss_mask") is not None
        else (training_goal == "person")
    )
    face_loss_weight = max(1.0, float(cfg.get("face_loss_weight", 2.25) or 2.25))
    ema_decay = max(0.0, min(0.99999, float(cfg["ema_decay"] if cfg.get("ema_decay") is not None else 0.995)))
    if training_routine == "style":
        noise_offset = max(noise_offset, 0.03)
    te_freeze_ratio = (
        float(cfg["te_freeze_ratio"])
        if cfg.get("te_freeze_ratio") is not None
        else (0.5 if training_routine == "person" else 0.0)
    )
    sample_every = max(0, int(cfg.get("sample_every_n_epochs", 1)))
    raw_sample_prompts = [str(p).strip() for p in (cfg.get("sample_prompts") or []) if str(p).strip()]
    parsed_samples = [
        _parse_sample_prompt(p, target_w, target_h, seed + i)
        for i, p in enumerate(raw_sample_prompts)
    ]
    do_samples = sample_every > 0 and len(parsed_samples) > 0
    network_dim = int(cfg.get("network_dim", 32))
    network_alpha = int(cfg.get("network_alpha", 16))
    use_locon = bool(cfg.get("use_locon", False))
    conv_dim = int(cfg.get("conv_dim", 16))
    conv_alpha = int(cfg.get("conv_alpha", 8))
    unet_lr = float(cfg.get("unet_lr", 1e-4))
    te_lr = float(cfg.get("text_encoder_lr", 0.0))
    lr_scheduler_name = str(cfg.get("lr_scheduler") or "cosine").strip().lower()
    warmup_pct = float(cfg.get("lr_warmup_percent", 10.0))

    allowed_ext = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    raw_items: list[dict[str, Any]] = []
    hash_acc = hashlib.sha256()

    for img_path in sorted(subset_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in allowed_ext:
            continue
        txt_path = subset_dir / f"{img_path.stem}.txt"
        caption = ""
        if txt_path.is_file():
            caption = txt_path.read_text(encoding="utf-8", errors="replace").strip()
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            orig_w, orig_h = im.size
        bw, bh = compute_bucket_size(orig_w, orig_h, target_w, target_h, enable_bucket, max_bucket_area=max_bucket_area, bucket_no_upscale=bucket_no_upscale)
        st = img_path.stat()
        hash_acc.update(f"{img_path.name}:{st.st_size}:{int(st.st_mtime)}:{bw}x{bh}:{caption}\n".encode("utf-8"))
        raw_items.append(
            {
                "filename": img_path.name,
                "path": str(img_path),
                "orig_w": orig_w,
                "orig_h": orig_h,
                "bucket_w": bw,
                "bucket_h": bh,
                "caption": caption,
                "loss_weight": float(sample_weights.get(img_path.name, 1.0)),
            }
        )

    # Attach DPO loser items and Mode (b) replay items from preference_manifest when present
    if pref_manifest is not None:
        winner_to_loser: dict[str, dict[str, Any]] = {}
        for pair in pref_dpo_pairs:
            wp = str(pair.get("winner_path") or "")
            if wp:
                winner_to_loser[Path(wp).name] = pair
                winner_to_loser[wp] = pair
        for item in list(raw_items):
            pair = winner_to_loser.get(item["path"]) or winner_to_loser.get(item["filename"])
            if pair and pair.get("loser_path") and Path(pair["loser_path"]).is_file():
                lp = Path(pair["loser_path"])
                with Image.open(lp) as lim:
                    lim = ImageOps.exif_transpose(lim)
                    lw, lh = lim.size
                lbw, lbh = compute_bucket_size(lw, lh, target_w, target_h, enable_bucket, max_bucket_area=max_bucket_area, bucket_no_upscale=bucket_no_upscale)
                loser_idx = len(raw_items)
                item["dpo_role"] = "winner"
                item["dpo_loser_idx"] = loser_idx
                raw_items.append(
                    {
                        "filename": lp.name,
                        "path": str(lp),
                        "orig_w": lw,
                        "orig_h": lh,
                        "bucket_w": lbw,
                        "bucket_h": lbh,
                        "caption": str(pair.get("caption") or item["caption"]),
                        "dpo_role": "loser",
                    }
                )
        if pref_mode == "continue" and pref_replay_dir and Path(pref_replay_dir).is_dir() and pref_replay_ratio > 0.0:
            rep_added = 0
            for rpath in sorted(Path(pref_replay_dir).iterdir()):
                if not rpath.is_file() or rpath.suffix.lower() not in allowed_ext:
                    continue
                rtxt = rpath.with_suffix(".txt")
                rcap = rtxt.read_text(encoding="utf-8", errors="replace").strip() if rtxt.is_file() else ""
                with Image.open(rpath) as rim:
                    rim = ImageOps.exif_transpose(rim)
                    rw, rh = rim.size
                rbw, rbh = compute_bucket_size(rw, rh, target_w, target_h, enable_bucket, max_bucket_area=max_bucket_area, bucket_no_upscale=bucket_no_upscale)
                raw_items.append(
                    {
                        "filename": f"replay_{rpath.name}",
                        "path": str(rpath),
                        "orig_w": rw,
                        "orig_h": rh,
                        "bucket_w": rbw,
                        "bucket_h": rbh,
                        "caption": rcap,
                        "dpo_role": "replay",
                    }
                )
                rep_added += 1
            if rep_added:
                log_line(f"Preference Mode (b) replay: loaded {rep_added} original project images (target ratio={pref_replay_ratio:.0%})")

    if not raw_items:
        raise RuntimeError(f"No training images found in {subset_dir}")

    dataset_sha = str(cfg.get("dataset_sha256") or "") or hash_acc.hexdigest()
    log_line(f"Dataset: {len(raw_items)} images × {repeats} repeats · batch_size={batch_size} × grad_accum={grad_accum_steps} (eff={batch_size * grad_accum_steps}) · epochs={epochs}")

    # ------------------------------------------------------------------
    # 3. Load SDXL / Pony Single-File Checkpoint
    # ------------------------------------------------------------------
    ckpt_path = str(cfg["base_model_path"])
    vae_path = str(cfg.get("vae_path") or "")
    emit_event({"event": "cache", "phase": "loading_model", "done": 0, "total": 1, "cache_hit": False})
    log_line(f"Loading checkpoint: {Path(ckpt_path).name}")

    from app.services.safetensors_io import detect_model_family

    ckpt_det = detect_model_family(path=Path(ckpt_path))
    if not ckpt_det.get("is_sdxl_compatible"):
        arch = ckpt_det.get("architecture") or ckpt_det.get("family") or "unknown"
        raise RuntimeError(
            f"Unsupported training checkpoint architecture '{arch}' for '{Path(ckpt_path).name}'. "
            "Plinth's native LoRA trainer requires an SDXL-architecture checkpoint (Standard SDXL, Pony, or Illustrious/NoobAI)."
        )

    pipe = StableDiffusionXLPipeline.from_single_file(
        ckpt_path,
        torch_dtype=torch.bfloat16,
        use_safetensors=ckpt_path.lower().endswith(".safetensors"),
    )

    if vae_path and Path(vae_path).is_file():
        log_line(f"Loading external VAE: {Path(vae_path).name}")
        pipe.vae = AutoencoderKL.from_single_file(vae_path, torch_dtype=torch.float32)

    unet = pipe.unet
    vae = pipe.vae
    text_encoder = pipe.text_encoder
    text_encoder_2 = pipe.text_encoder_2
    tokenizer = pipe.tokenizer
    tokenizer_2 = pipe.tokenizer_2
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    del pipe
    gc.collect()

    # Determine prediction type (epsilon vs v_prediction)
    pred_type = str(cfg.get("prediction_type") or noise_scheduler.config.prediction_type or "epsilon")
    noise_scheduler.config.prediction_type = pred_type
    log_line(f"Prediction type: {pred_type} · Family: {model_family} · CLIP hidden state: penultimate (-2)")

    # ------------------------------------------------------------------
    # 4. Dataset-Hash Disk + GPU-Resident Latent & TE Pre-Caching
    # ------------------------------------------------------------------
    cache_root = Path(cfg.get("train_cache_dir") or "/workspace/plinth/train_cache")
    cache_root.mkdir(parents=True, exist_ok=True)

    vae_fp = _file_fingerprint(vae_path) if vae_path else _file_fingerprint(ckpt_path)
    latent_key = compute_latent_cache_key(
        dataset_sha=dataset_sha,
        vae_fp=vae_fp,
        target_w=target_w,
        target_h=target_h,
        enable_bucket=enable_bucket,
        bucket_no_upscale=bucket_no_upscale,
        max_bucket_area=max_bucket_area,
        enable_face_loss_mask=enable_face_loss_mask,
        face_loss_weight=face_loss_weight,
        pref_manifest_hash=pref_manifest_hash,
    )
    latent_cache_path = cache_root / f"latents_{latent_key}.pt"

    latents_data: list[dict[str, Any]] = []
    if latent_cache_path.is_file():
        log_line(f"Latent cache HIT ({latent_cache_path.name}) — skipping VAE encoding!")
        emit_event({"event": "cache", "phase": "latents", "done": len(raw_items), "total": len(raw_items), "cache_hit": True})
        latents_data = torch.load(latent_cache_path, map_location="cpu", weights_only=False)
    else:
        log_line(f"Encoding {len(raw_items)} images into VAE latents (fp32 encode -> bf16 cache)...")
        vae.to(device=device, dtype=torch.float32)
        vae.eval()
        vae.requires_grad_(False)
        scaling_factor = float(getattr(vae.config, "scaling_factor", 0.13025))

        # Group by bucket for fast batched VAE encoding
        by_bucket: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, item in enumerate(raw_items):
            by_bucket[(item["bucket_w"], item["bucket_h"])].append(idx)

        latents_by_idx: dict[int, dict[str, Any]] = {}
        done = 0
        faces_detected = 0
        vae_bs = vae_encode_batch

        import numpy as np

        with torch.inference_mode():
            for (bw, bh), idxs in by_bucket.items():
                for start in range(0, len(idxs), vae_bs):
                    chunk = idxs[start : start + vae_bs]
                    batch_tensors = []
                    meta_chunk = []
                    for idx in chunk:
                        item = raw_items[idx]
                        with Image.open(item["path"]) as im:
                            im = ImageOps.exif_transpose(im).convert("RGB")
                            ow, oh = im.size
                            # Aspect-preserving resize + center crop to exact (bw, bh)
                            scale = max(bw / ow, bh / oh)
                            rw, rh = int(round(ow * scale)), int(round(oh * scale))
                            if (rw, rh) != (ow, oh):
                                im = im.resize((rw, rh), Image.Resampling.LANCZOS)
                            left = max(0, (rw - bw) // 2)
                            top = max(0, (rh - bh) // 2)
                            im = im.crop((left, top, left + bw, top + bh))
                            f_mask: Optional[torch.Tensor] = None
                            if enable_face_loss_mask and face_loss_weight > 1.0:
                                f_boxes = detect_face_boxes_for_training(im)
                                if f_boxes:
                                    faces_detected += 1
                                f_mask = build_face_loss_mask(
                                    bh // 8,
                                    bw // 8,
                                    f_boxes,
                                    bw,
                                    bh,
                                    face_weight=face_loss_weight,
                                ).to(dtype=torch.bfloat16)
                            arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
                            t = torch.from_numpy(arr).permute(2, 0, 1)
                            batch_tensors.append(t)
                            # Kohya/Stability SDXL time_ids: [orig_h, orig_w, crop_top, crop_left, bucket_h, bucket_w]
                            meta_chunk.append((idx, oh, ow, top, left, bh, bw, f_mask))

                    pixel_batch = torch.stack(batch_tensors, dim=0).to(device=device, dtype=torch.float32)
                    dist = vae.encode(pixel_batch).latent_dist
                    lat_batch = (dist.sample() * scaling_factor).to(dtype=torch.bfloat16).cpu()
                    for b_i, (idx, oh_, ow_, top, left, bh_, bw_, f_mask) in enumerate(meta_chunk):
                        tid = compute_sdxl_time_ids(oh_, ow_, top, left, bh_, bw_)
                        entry: dict[str, Any] = {
                            "latent": lat_batch[b_i],
                            "time_ids": torch.tensor(tid, dtype=torch.bfloat16),
                            "bucket": (bw_, bh_),
                        }
                        if f_mask is not None:
                            entry["face_mask"] = f_mask
                        latents_by_idx[idx] = entry
                    done += len(chunk)
                    emit_event({"event": "cache", "phase": "latents", "done": done, "total": len(raw_items), "cache_hit": False})

        latents_data = [latents_by_idx[i] for i in range(len(raw_items))]
        tmp_cache = latent_cache_path.with_suffix(".pt.part")
        torch.save(latents_data, tmp_cache)
        tmp_cache.replace(latent_cache_path)
        if enable_face_loss_mask and face_loss_weight > 1.0:
            log_line(f"Face-weighted loss masking ({face_loss_weight:.2f}x): detected faces in {faces_detected}/{len(raw_items)} images")
        log_line(f"Saved latent cache to {latent_cache_path.name}")

    # Offload VAE to CPU (0 MB GPU VRAM!) when per-epoch previews are enabled, else free completely
    vae_scaling_factor = float(getattr(vae.config, "scaling_factor", 0.13025))
    if do_samples:
        vae.to(device="cpu")
        vae.eval()
        vae.requires_grad_(False)
    else:
        del vae
        vae = None  # type: ignore[assignment]
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Helper: Encode Prompts with CLIP-L + CLIP-G (75-token chunking + clip_skip)
    # ------------------------------------------------------------------
    def encode_prompt_batch(
        prompts: list[str],
        te1: nn.Module,
        te2: nn.Module,
        no_grad: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = torch.inference_mode() if no_grad else torch.enable_grad()
        # Live TE forward (TE LoRA training): run under bf16 autocast like the UNet so the
        # bf16 base weights and fp32 LoRA weights always mix cleanly.
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if (not no_grad and torch.cuda.is_available())
            else contextlib.nullcontext()
        )
        with ctx, amp_ctx:
            # Tokenize up to 225 tokens (3 x 75-token chunks) for long captions
            max_chunks = 3
            chunk_len = 75

            def _encode_one(tok: Any, te: nn.Module, is_te2: bool) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
                bos = tok.bos_token_id
                eos = tok.eos_token_id
                # CRITICAL SDXL/Pony rule: OpenCLIP ViT-bigG (tokenizer_2) MUST pad with 0, NOT eos!
                # CLIP-L (tokenizer) pads with eos (49407).
                if is_te2:
                    pad = 0
                else:
                    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

                all_ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
                n_chunks = 1
                for ids in all_ids:
                    n_chunks = max(n_chunks, min(max_chunks, max(1, math.ceil(len(ids) / chunk_len))))

                chunk_embeds = []
                pooled_first = None
                for c_idx in range(n_chunks):
                    batch_ids = []
                    for ids in all_ids:
                        sub = ids[c_idx * chunk_len : (c_idx + 1) * chunk_len]
                        seq = [bos] + sub + [eos]
                        if len(seq) < 77:
                            seq = seq + [pad] * (77 - len(seq))
                        batch_ids.append(seq[:77])
                    input_ids = torch.tensor(batch_ids, dtype=torch.long, device=device)
                    out = te(input_ids, output_hidden_states=True)
                    if is_te2:
                        # SDXL CLIP-G always uses penultimate hidden state (-2) and pooled text_embeds (out[0])
                        hidden = out.hidden_states[-2]
                        if c_idx == 0:
                            pooled_first = out[0]
                    else:
                        # Uniform penultimate hidden state (-2) across all SDXL families (matches Kohya sd-scripts)
                        hidden = out.hidden_states[-2]
                    chunk_embeds.append(hidden)

                return strip_inner_chunk_bos_eos(chunk_embeds), pooled_first

            e1, _ = _encode_one(tokenizer, te1, is_te2=False)
            e2, pooled = _encode_one(tokenizer_2, te2, is_te2=True)
            prompt_embeds = torch.cat([e1, e2], dim=-1)
            return prompt_embeds, pooled  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Pass 2: Pre-cache Text Embeddings when Text Encoders are Frozen
    # ------------------------------------------------------------------
    # When train_te=False, pre-encode N variants per image (for tag shuffle/dropout)
    # so we get full caption regularization AND unload TEs to 0 MB VRAM!
    te_cache: Optional[list[list[tuple[torch.Tensor, torch.Tensor]]]] = None
    uncond_te_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    pad_token_embed: Optional[torch.Tensor] = None
    sample_te_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    if not train_te:
        n_variants = DEFAULT_CACHED_CAPTION_VARIANTS if (shuffle_tags or tag_dropout_rate > 0.0) else 1
        te_key = hashlib.sha256(
            f"te_v4|{dataset_sha}|{_file_fingerprint(ckpt_path)}|hs=-2|kt={keep_tokens}|"
            f"sh={int(shuffle_tags)}|td={tag_dropout_rate}|nv={n_variants}".encode("utf-8")
        ).hexdigest()[:20]
        te_cache_path = cache_root / f"te_{te_key}.pt"

        if te_cache_path.is_file():
            log_line(f"Text-Encoder cache HIT ({te_cache_path.name}) — skipping CLIP encoding!")
            emit_event({"event": "cache", "phase": "text_encoders", "done": len(raw_items), "total": len(raw_items), "cache_hit": True})
            loaded_te = torch.load(te_cache_path, map_location="cpu", weights_only=False)
            te_cache = loaded_te["variants"]
            uncond_te_cache = loaded_te["uncond"]
            pad_token_embed = uncond_te_cache[0][-1].detach().clone()
        else:
            log_line(f"Pre-encoding {len(raw_items)} captions ({n_variants} variant(s) each) with CLIP-L + CLIP-G...")
            text_encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
            text_encoder_2.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

            var_rng = random.Random(seed + 1337)
            ue, up = encode_prompt_batch([""], text_encoder, text_encoder_2, no_grad=True)
            uncond_te_cache = (ue[0].to(torch.bfloat16).cpu(), up[0].to(torch.bfloat16).cpu())
            pad_token_embed = uncond_te_cache[0][-1].detach().clone()

            te_cache = []
            for idx, item in enumerate(raw_items):
                cap = item["caption"]
                prompts_v = [cap]
                for _ in range(n_variants - 1):
                    prompts_v.append(
                        augment_caption(
                            cap,
                            keep_tokens=keep_tokens,
                            shuffle_tags=shuffle_tags,
                            tag_dropout_rate=tag_dropout_rate,
                            caption_dropout_rate=0.0,
                            rng=var_rng,
                        )
                    )
                pe, po = encode_prompt_batch(prompts_v, text_encoder, text_encoder_2, no_grad=True)
                variants_list = [
                    (pe[v].to(torch.bfloat16).cpu(), po[v].to(torch.bfloat16).cpu())
                    for v in range(len(prompts_v))
                ]
                te_cache.append(variants_list)
                if (idx + 1) % 8 == 0 or (idx + 1) == len(raw_items):
                    emit_event({"event": "cache", "phase": "text_encoders", "done": idx + 1, "total": len(raw_items), "cache_hit": False})

            tmp_te = te_cache_path.with_suffix(".pt.part")
            torch.save({"variants": te_cache, "uncond": uncond_te_cache}, tmp_te)
            tmp_te.replace(te_cache_path)
            log_line(f"Saved Text-Encoder cache to {te_cache_path.name}")

        # Pre-encode per-epoch sample prompts BEFORE deleting frozen TEs from VRAM!
        sample_te_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if do_samples:
            text_encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
            text_encoder_2.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
            for sp in parsed_samples:
                pos_e, pos_p = encode_prompt_batch([sp["prompt"]], text_encoder, text_encoder_2, no_grad=True)
                neg_e, neg_p = encode_prompt_batch([sp["negative_prompt"]], text_encoder, text_encoder_2, no_grad=True)
                sample_te_cache.append((pos_e.cpu(), pos_p.cpu(), neg_e.cpu(), neg_p.cpu()))

        # Completely delete frozen text encoders from VRAM before Epoch 1!
        del text_encoder, text_encoder_2
        text_encoder = None
        text_encoder_2 = None
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Move Cached Latents & TE Embeddings Directly Into GPU VRAM (< 2 GB)
    # Eliminates CPU -> GPU PCIe transfer overhead on every training step!
    # ------------------------------------------------------------------
    cache_bytes = sum(
        d["latent"].numel() * d["latent"].element_size() + d["time_ids"].numel() * d["time_ids"].element_size()
        for d in latents_data
    )
    if te_cache is not None:
        for vlist in te_cache:
            for pe, po in vlist:
                cache_bytes += pe.numel() * pe.element_size() + po.numel() * po.element_size()

    gpu_resident_cache = cache_bytes < (2 * 1024 ** 3)
    if gpu_resident_cache:
        for d in latents_data:
            d["latent"] = d["latent"].to(device=device, non_blocking=True)
            d["time_ids"] = d["time_ids"].to(device=device, non_blocking=True)
            if "face_mask" in d and d["face_mask"] is not None:
                d["face_mask"] = d["face_mask"].to(device=device, non_blocking=True)
        if te_cache is not None:
            te_cache = [
                [(pe.to(device=device, non_blocking=True), po.to(device=device, non_blocking=True)) for pe, po in vlist]
                for vlist in te_cache
            ]
        if uncond_te_cache is not None:
            uncond_te_cache = (
                uncond_te_cache[0].to(device=device, non_blocking=True),
                uncond_te_cache[1].to(device=device, non_blocking=True),
            )
        if pad_token_embed is not None:
            pad_token_embed = pad_token_embed.to(device=device, non_blocking=True)
        log_line(f"Pinned {cache_bytes / (1024 ** 2):.1f} MB dataset cache directly in GPU VRAM (zero PCIe overhead)")

    # ------------------------------------------------------------------
    # 5. Prepare UNet (pure bf16 + Fused SDPA) & Inject Kohya-Compatible LoRA
    # ------------------------------------------------------------------
    unet.to(device=device, dtype=torch.bfloat16)
    unet.requires_grad_(False)
    unet.set_attn_processor(AttnProcessor2_0())
    if use_grad_ckpt:
        unet.enable_gradient_checkpointing()
    unet.train()

    if train_te and text_encoder is not None and text_encoder_2 is not None:
        text_encoder.to(device=device, dtype=torch.bfloat16)
        text_encoder_2.to(device=device, dtype=torch.bfloat16)
        text_encoder.requires_grad_(False)
        text_encoder_2.requires_grad_(False)
        if use_grad_ckpt:
            if hasattr(text_encoder, "gradient_checkpointing_enable"):
                text_encoder.gradient_checkpointing_enable()
            if hasattr(text_encoder_2, "gradient_checkpointing_enable"):
                text_encoder_2.gradient_checkpointing_enable()
            # Make the embedding output require grad so torch.utils.checkpoint never skips the
            # backward pass through the (frozen-embedding) text encoders -> LoRA TE grads flow.
            for _te in (text_encoder, text_encoder_2):
                if hasattr(_te, "enable_input_require_grads"):
                    _te.enable_input_require_grads()
        text_encoder.train()
        text_encoder_2.train()

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, kohya_name: str, rank: int, alpha: int, dropout: float = 0.0) -> None:
            super().__init__()
            self.base = base
            self.kohya_name = kohya_name
            self.rank = rank
            self.alpha = float(alpha)
            self.scale = float(alpha) / float(rank)
            self.dropout = float(dropout)
            # Keep LoRA weights in fp32 for rock-solid optimizer precision (tiny VRAM footprint)
            self.lora_down = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32, device=device)
            self.lora_up = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32, device=device)
            nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_up.weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            lx = x.to(torch.float32)
            if self.dropout > 0.0 and self.training:
                lx = F.dropout(lx, p=self.dropout, training=True)
            lora_out = self.lora_up(self.lora_down(lx)) * self.scale
            return base_out + lora_out.to(base_out.dtype)

    class LoRAConv2d(nn.Module):
        def __init__(self, base: nn.Conv2d, kohya_name: str, rank: int, alpha: int, dropout: float = 0.0) -> None:
            super().__init__()
            self.base = base
            self.kohya_name = kohya_name
            self.rank = rank
            self.alpha = float(alpha)
            self.scale = float(alpha) / float(rank)
            self.dropout = float(dropout)
            self.lora_down = nn.Conv2d(
                base.in_channels,
                rank,
                kernel_size=base.kernel_size,
                stride=base.stride,
                padding=base.padding,
                dilation=base.dilation,
                groups=base.groups,
                bias=False,
                dtype=torch.float32,
                device=device,
            )
            self.lora_up = nn.Conv2d(
                rank,
                base.out_channels,
                kernel_size=(1, 1),
                stride=(1, 1),
                padding=(0, 0),
                bias=False,
                dtype=torch.float32,
                device=device,
            )
            nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_up.weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            lx = x.to(torch.float32)
            if self.dropout > 0.0 and self.training:
                lx = F.dropout(lx, p=self.dropout, training=True)
            lora_out = self.lora_up(self.lora_down(lx)) * self.scale
            return base_out + lora_out.to(base_out.dtype)

    lora_modules: list[nn.Module] = []
    unet_params: list[nn.Parameter] = []
    te_params: list[nn.Parameter] = []

    def _inject_module(
        root: nn.Module,
        prefix: str,
        target_linear_suffixes: tuple[str, ...],
        allow_conv: bool,
        param_bucket: list[nn.Parameter],
    ) -> int:
        count = 0
        # Collect targets first so we don't mutate during named_modules() iteration
        targets: list[tuple[nn.Module, str, str, nn.Module]] = []
        for full_name, mod in root.named_modules():
            if not full_name:
                continue
            is_lin = isinstance(mod, nn.Linear) and full_name.endswith(target_linear_suffixes)
            is_conv = (
                allow_conv
                and isinstance(mod, nn.Conv2d)
                and any(k in full_name for k in ("resnets", "downsamplers", "upsamplers", "proj_in", "proj_out"))
            )
            if not (is_lin or is_conv):
                continue
            parts = full_name.split(".")
            parent = root
            for p in parts[:-1]:
                parent = getattr(parent, p)
            targets.append((parent, parts[-1], full_name, mod))

        for parent, attr, full_name, mod in targets:
            kohya_name = f"{prefix}_{full_name.replace('.', '_')}"
            # Export key: standard Kohya/SGM SDXL block naming for the UNet (input_blocks /
            # middle_block / output_blocks) so Forge / A1111 / ComfyUI load every UNet weight.
            # Internal kohya_name stays Diffusers-style so classify_sdxl_key() and
            # resume_state.pt keys remain consistent with earlier runs.
            if prefix == "lora_unet":
                export_key = f"{prefix}_{diffusers_unet_name_to_kohya_sdxl(full_name).replace('.', '_')}"
            elif prefix == "lora_te1":
                # Always export canonical Kohya CLIP-L names (lora_te1_text_model_...),
                # even when transformers 5 flattens CLIPTextModel (lora_te1_encoder_...).
                export_key = canonical_lora_key(kohya_name)
            else:
                export_key = kohya_name
            if isinstance(mod, nn.Linear):
                wrapper: nn.Module = LoRALinear(mod, kohya_name, network_dim, network_alpha, dropout=network_dropout)
            else:
                wrapper = LoRAConv2d(mod, kohya_name, conv_dim, conv_alpha, dropout=network_dropout)  # type: ignore[arg-type]
            wrapper.export_key = export_key  # type: ignore[attr-defined]
            setattr(parent, attr, wrapper)
            lora_modules.append(wrapper)
            param_bucket.extend([wrapper.lora_down.weight, wrapper.lora_up.weight])  # type: ignore[attr-defined]
            count += 1
        return count

    unet_lin_suffixes = (
        "to_q", "to_k", "to_v", "to_out.0",
        "ff.net.0.proj", "ff.net.2",
        "proj_in", "proj_out",
    )
    n_unet_lora = _inject_module(unet, "lora_unet", unet_lin_suffixes, allow_conv=use_locon, param_bucket=unet_params)

    n_te_lora = 0
    if train_te and text_encoder is not None and text_encoder_2 is not None:
        te_lin_suffixes = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
        n_te_lora += _inject_module(text_encoder, "lora_te1", te_lin_suffixes, allow_conv=False, param_bucket=te_params)
        n_te_lora += _inject_module(text_encoder_2, "lora_te2", te_lin_suffixes, allow_conv=False, param_bucket=te_params)

    dpo_ref_snapshot: Optional[dict[str, tuple[Any, Any]]] = None
    if pref_starting_state is not None:
        loaded_n, dpo_ref_snapshot = load_starting_lora_into_modules(lora_modules, pref_starting_state)
        log_line(f"Loaded starting LoRA weights into {loaded_n}/{len(lora_modules)} modules (frozen bf16 DPO reference snapshot ready)")
        pref_starting_state = None

    total_trainable = sum(p.numel() for p in unet_params) + sum(p.numel() for p in te_params)
    log_line(
        f"Injected {n_unet_lora} UNet LoRA modules"
        + (f" + {n_te_lora} TE LoRA modules" if n_te_lora else "")
        + f" ({total_trainable / 1e6:.2f}M trainable params, dim={network_dim}, alpha={network_alpha})"
    )

    # ------------------------------------------------------------------
    # 6. Build Block-Targeted Param Groups, Optimizer & Multi-Stage Scheduler
    # ------------------------------------------------------------------
    opt_choice = str(cfg.get("optimizer_type") or cfg.get("optimizer") or tier_profile.get("optimizer_type", "adamw8bit")).strip().lower()
    block_mults = _ROUTINE_BLOCK_MULTS.get(training_routine, {})

    # Group UNet LoRA params by (block_mult, is_polish_block) for fast fused CUDA AdamW
    unet_group_buckets: dict[tuple[float, bool], list[nn.Parameter]] = defaultdict(list)
    for mod in lora_modules:
        kname = str(getattr(mod, "kohya_name", ""))
        if not kname.startswith("lora_unet_"):
            continue
        blk = classify_sdxl_key(kname)
        bmult = float(block_mults.get(blk, 1.0)) if block_mults else 1.0
        is_polish = False
        unet_group_buckets[(round(bmult, 4), is_polish)].extend(
            [mod.lora_down.weight, mod.lora_up.weight]  # type: ignore[attr-defined]
        )

    param_groups: list[dict[str, Any]] = []
    group_kinds: list[str] = []  # "unet" | "unet_polish" | "te"
    for (bmult, is_polish), plist in sorted(unet_group_buckets.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        if not plist:
            continue
        param_groups.append({"params": plist, "lr": unet_lr * bmult})
        group_kinds.append("unet_polish" if is_polish else "unet")

    effective_te_lr = te_lr

    if te_params and effective_te_lr > 0.0:
        param_groups.append({"params": te_params, "lr": effective_te_lr})
        group_kinds.append("te")

    log_line(
        f"Training routine: {training_routine} ({len(param_groups)} param group(s), "
        f"loss={loss_type}, noise_offset={noise_offset}, te_lr={effective_te_lr:.2e})"
    )

    def _build_optimizer(name: str) -> torch.optim.Optimizer:
        if name == "prodigy":
            try:
                from prodigyopt import Prodigy
                for pg in param_groups:
                    pg["lr"] = 1.0
                return Prodigy(param_groups, lr=1.0, weight_decay=0.01, safeguard_warmup=True, use_bias_correction=True)
            except Exception as exc:
                log_line(f"Prodigy unavailable ({exc}); falling back to fused AdamW.")
                name = "adamw_fused"
        if name == "adafactor":
            try:
                from transformers import Adafactor
                return Adafactor(param_groups, scale_parameter=False, relative_step=False, warmup_init=False)
            except Exception as exc:
                log_line(f"Adafactor unavailable ({exc}); falling back to fused AdamW.")
                name = "adamw_fused"
        if name == "adamw8bit":
            try:
                import bitsandbytes as bnb
                return bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
            except Exception as exc:
                log_line(f"AdamW8bit unavailable ({exc}); falling back to fused AdamW.")
                name = "adamw_fused"
        try:
            return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8, fused=True)
        except Exception:
            return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)

    optimizer = _build_optimizer(opt_choice)
    log_line(f"Optimizer: {optimizer.__class__.__name__} (requested={opt_choice})")

    # Build bucketed step schedule to compute exact total_steps
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, item in enumerate(raw_items):
        buckets[(item["bucket_w"], item["bucket_h"])].append(idx)

    def build_epoch_batches(epoch_idx: int) -> list[list[int]]:
        ep_rng = random.Random(seed + epoch_idx * 10007)
        all_batches: list[list[int]] = []
        if pref_manifest is not None:
            pref_by_bucket: dict[tuple[int, int], list[int]] = defaultdict(list)
            replay_by_bucket: dict[tuple[int, int], list[int]] = defaultdict(list)
            for bkey, idxs in buckets.items():
                for i in idxs:
                    role = raw_items[i].get("dpo_role", "")
                    if role == "loser":
                        continue
                    elif role == "replay":
                        replay_by_bucket[bkey].append(i)
                    else:
                        pref_by_bucket[bkey].append(i)
            pref_batches: list[list[int]] = []
            for _bkey, idxs in pref_by_bucket.items():
                expanded = idxs * repeats
                ep_rng.shuffle(expanded)
                eff_bs = 1 if (pref_dpo_pairs and vram_total_gb <= 18.0) else batch_size
                for s in range(0, len(expanded), eff_bs):
                    pref_batches.append(expanded[s : s + eff_bs])
            replay_batches: list[list[int]] = []
            for _bkey, idxs in replay_by_bucket.items():
                ep_rng.shuffle(idxs)
                for s in range(0, len(idxs), batch_size):
                    replay_batches.append(idxs[s : s + batch_size])
            if replay_batches and pref_replay_ratio > 0.0:
                all_batches = mix_replay_schedule(
                    pref_batches,
                    replay_batches,
                    replay_ratio=pref_replay_ratio,
                    seed=seed + epoch_idx * 10007,
                )
            else:
                all_batches = pref_batches
                ep_rng.shuffle(all_batches)
            return all_batches
        for _bkey, idxs in buckets.items():
            expanded = idxs * repeats
            ep_rng.shuffle(expanded)
            for s in range(0, len(expanded), batch_size):
                all_batches.append(expanded[s : s + batch_size])
        ep_rng.shuffle(all_batches)
        return all_batches

    micro_batches_per_epoch = len(build_epoch_batches(0))
    steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / grad_accum_steps))
    if max_train_steps > 0:
        epochs = max(1, math.ceil(max_train_steps / steps_per_epoch))
        total_steps = max_train_steps
    else:
        total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(round(total_steps * (warmup_pct / 100.0)))

    stage_state: dict[str, Any] = {
        "name": "Training",
        "freeze_te": False,
        "polish_mult": 1.0,
        "tag_dropout": tag_dropout_rate,
        "caption_dropout": caption_dropout_rate,
        "shuffle_tags": shuffle_tags,
    }

    def _base_lr_factor(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        if lr_scheduler_name == "constant_with_warmup":
            return 1.0
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        if lr_scheduler_name == "cosine_with_restarts":
            cycles = 2.0
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * ((progress * cycles) % 1.0))))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    lr_lambdas = []
    for gkind in group_kinds:
        if gkind == "te":
            lr_lambdas.append(lambda step: 0.0 if stage_state["freeze_te"] else _base_lr_factor(step))
        elif gkind == "unet_polish":
            lr_lambdas.append(lambda step: _base_lr_factor(step) * float(stage_state["polish_mult"]))
        else:
            lr_lambdas.append(_base_lr_factor)

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambdas)

    # Weight EMA over trainable LoRA weights (raw weights remain untouched for optimizer steps)
    ema_named_params: dict[str, nn.Parameter] = {}
    for _m in lora_modules:
        ema_named_params[f"{_m.kohya_name}.down"] = _m.lora_down.weight  # type: ignore[attr-defined]
        ema_named_params[f"{_m.kohya_name}.up"] = _m.lora_up.weight  # type: ignore[attr-defined]
    lora_ema: Optional[LoRAWeightEMA] = (
        LoRAWeightEMA(ema_named_params, decay=ema_decay) if ema_decay > 0.0 else None
    )

    # ------------------------------------------------------------------
    # Optional Resume from Checkpoint
    # ------------------------------------------------------------------
    start_epoch = 1
    global_step = 0
    resume_from = str(cfg.get("resume_from") or "").strip()
    if resume_from and Path(resume_from).is_file():
        log_line(f"Resuming training state from {resume_from}")
        ckpt_state = torch.load(resume_from, map_location=device, weights_only=False)
        mod_map = {m.kohya_name: m for m in lora_modules}  # type: ignore[attr-defined]
        for m in lora_modules:
            mod_map.setdefault(canonical_lora_key(m.kohya_name), m)  # type: ignore[attr-defined]
        for kname, wdict in ckpt_state.get("lora_weights", {}).items():
            mod = mod_map.get(kname) or mod_map.get(canonical_lora_key(kname))
            if mod is not None:
                mod.lora_down.weight.data.copy_(wdict["down"].to(device))  # type: ignore[attr-defined]
                mod.lora_up.weight.data.copy_(wdict["up"].to(device))  # type: ignore[attr-defined]
        if "optimizer" in ckpt_state:
            optimizer.load_state_dict(ckpt_state["optimizer"])
        if "scheduler" in ckpt_state:
            lr_scheduler.load_state_dict(ckpt_state["scheduler"])
        if lora_ema is not None and ckpt_state.get("ema"):
            ema_state = dict(ckpt_state["ema"])
            if isinstance(ema_state.get("shadow"), dict):
                # Map EMA shadow keys saved under either CLIP-L spelling onto current module names.
                by_canon = {canonical_lora_key(k): k for k in ema_named_params}
                ema_state["shadow"] = {
                    by_canon.get(canonical_lora_key(k), k): v for k, v in ema_state["shadow"].items()
                }
            lora_ema.load_state_dict(ema_state, device=device)
        start_epoch = int(ckpt_state.get("next_epoch", 1))
        global_step = int(ckpt_state.get("global_step", 0))

    # Precompute alphas_cumprod on GPU for Min-SNR gamma (no CPU sync!)
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
    num_train_timesteps = int(noise_scheduler.config.num_train_timesteps)

    all_captions = [item["caption"] for item in raw_items]
    base_model_name = Path(ckpt_path).name if ckpt_path else ""

    def export_kohya_lora(filename: str, epoch_num: int, step_num: int) -> Path:
        tensors: dict[str, torch.Tensor] = {}
        for mod in lora_modules:
            kname = getattr(mod, "export_key", None) or mod.kohya_name  # type: ignore[attr-defined]
            raw_down = mod.lora_down.weight  # type: ignore[attr-defined]
            raw_up = mod.lora_up.weight  # type: ignore[attr-defined]
            w_down = (
                lora_ema.export_weight(f"{mod.kohya_name}.down", raw_down)  # type: ignore[attr-defined]
                if lora_ema is not None
                else raw_down
            )
            w_up = (
                lora_ema.export_weight(f"{mod.kohya_name}.up", raw_up)  # type: ignore[attr-defined]
                if lora_ema is not None
                else raw_up
            )
            tensors[f"{kname}.lora_down.weight"] = w_down.detach().to(torch.float16).cpu().contiguous()
            tensors[f"{kname}.lora_up.weight"] = w_up.detach().to(torch.float16).cpu().contiguous()
            tensors[f"{kname}.alpha"] = torch.tensor(float(mod.alpha), dtype=torch.float32)  # type: ignore[attr-defined]

        metadata = build_lora_safetensors_metadata(
            slug=slug,
            network_dim=network_dim,
            network_alpha=network_alpha,
            unet_lr=unet_lr,
            text_encoder_lr=te_lr,
            min_snr_gamma=min_snr_gamma,
            huber_schedule=huber_schedule,
            huber_c=huber_c,
            ip_noise_gamma=ip_noise_gamma,
            captions=all_captions,
            repeats=repeats,
            target_w=target_w,
            target_h=target_h,
            enable_bucket=enable_bucket,
            bucket_no_upscale=bucket_no_upscale,
            clip_skip=clip_skip,
            epoch_num=epoch_num,
            num_epochs=epochs,
            step_num=step_num,
            lr_scheduler=lr_scheduler_name,
            optimizer_name=opt_choice,
            noise_offset=noise_offset,
            flip_aug=flip_aug,
            network_dropout=network_dropout,
            base_model_name=base_model_name,
            prediction_type=pred_type,
            dataset_sha=dataset_sha,
            training_goal=training_goal,
            ema_decay=ema_decay,
            face_loss_weight=face_loss_weight if enable_face_loss_mask else 1.0,
            loss_type=loss_type,
        )
        dest = output_dir / filename
        _save_safetensors_atomic(tensors, metadata, dest)
        return dest

    def save_resume_state(next_epoch: int, step_num: int) -> None:
        state_path = output_dir / "resume_state.pt"
        tmp_path = output_dir / ".resume_state.pt.part"
        lora_w = {
            m.kohya_name: {  # type: ignore[attr-defined]
                "down": m.lora_down.weight.detach().cpu(),  # type: ignore[attr-defined]
                "up": m.lora_up.weight.detach().cpu(),  # type: ignore[attr-defined]
            }
            for m in lora_modules
        }
        torch.save(
            {
                "lora_weights": lora_w,
                "optimizer": optimizer.state_dict(),
                "scheduler": lr_scheduler.state_dict(),
                "ema": lora_ema.state_dict() if lora_ema is not None else None,
                "next_epoch": next_epoch,
                "global_step": step_num,
            },
            tmp_path,
        )
        tmp_path.replace(state_path)

    face_scorer: Optional[FaceSimilarityScorer] = None
    epoch_face_scores: dict[int, float] = {}
    epoch_saved_filenames: dict[int, str] = {}
    if do_samples:
        try:
            _scorer = FaceSimilarityScorer()
            _ref_imgs: list[Image.Image] = []
            for _item in raw_items[:24]:
                try:
                    with Image.open(_item["path"]) as _im:
                        _ref_imgs.append(ImageOps.exif_transpose(_im).convert("RGB"))
                except Exception:
                    continue
            n_ref = _scorer.fit_reference_images(_ref_imgs)
            if n_ref > 0:
                face_scorer = _scorer
                log_line(f"Auto best-epoch scorer ready ({_scorer.backend}, {n_ref} reference portrait(s))")
        except Exception as _exc:
            log_line(f"Auto best-epoch scorer skipped (non-fatal): {_exc}")

    def render_epoch_samples(epoch_num: int) -> None:
        if not do_samples or vae is None:
            return
        import numpy as np

        sample_dir = output_dir / "sample"
        sample_dir.mkdir(parents=True, exist_ok=True)
        log_line(f"Rendering {len(parsed_samples)} per-epoch preview(s) for epoch {epoch_num}...")
        rendered_previews: list[Image.Image] = []

        was_unet_training = unet.training
        unet.eval()
        if text_encoder is not None:
            text_encoder.eval()
        if text_encoder_2 is not None:
            text_encoder_2.eval()

        vae_dtype = preview_vae_dtype
        try:
            eval_sched = EulerAncestralDiscreteScheduler.from_config(noise_scheduler.config)
            vae.to(device=device, dtype=vae_dtype)
            vae.eval()

            with torch.inference_mode():
                for p_idx, sp in enumerate(parsed_samples):
                    if should_stop():
                        break
                    sw, sh = int(sp["width"]), int(sp["height"])
                    s_steps = int(sp["steps"])
                    s_cfg = float(sp["cfg_scale"])
                    s_seed = int(sp["seed"])

                    if sample_te_cache and p_idx < len(sample_te_cache):
                        pos_e, pos_p, neg_e, neg_p = sample_te_cache[p_idx]
                        pos_e = pos_e.to(device=device, dtype=torch.bfloat16)
                        pos_p = pos_p.to(device=device, dtype=torch.bfloat16)
                        neg_e = neg_e.to(device=device, dtype=torch.bfloat16)
                        neg_p = neg_p.to(device=device, dtype=torch.bfloat16)
                    elif text_encoder is not None and text_encoder_2 is not None:
                        pos_e, pos_p = encode_prompt_batch([sp["prompt"]], text_encoder, text_encoder_2, no_grad=True)
                        neg_e, neg_p = encode_prompt_batch([sp["negative_prompt"]], text_encoder, text_encoder_2, no_grad=True)
                        pos_e, pos_p = pos_e.to(torch.bfloat16), pos_p.to(torch.bfloat16)
                        neg_e, neg_p = neg_e.to(torch.bfloat16), neg_p.to(torch.bfloat16)
                    else:
                        continue

                    # Pad pos/neg prompt_embeds to same sequence length if needed
                    if pos_e.shape[1] != neg_e.shape[1]:
                        mseq = max(pos_e.shape[1], neg_e.shape[1])
                        if pos_e.shape[1] < mseq:
                            pos_e = F.pad(pos_e, (0, 0, 0, mseq - pos_e.shape[1]))
                        if neg_e.shape[1] < mseq:
                            neg_e = F.pad(neg_e, (0, 0, 0, mseq - neg_e.shape[1]))

                    cond_embeds = torch.cat([neg_e, pos_e], dim=0)
                    cond_pooled = torch.cat([neg_p, pos_p], dim=0)
                    t_ids = torch.tensor([[sh, sw, 0, 0, sh, sw]], device=device, dtype=torch.bfloat16)
                    cond_time_ids = torch.cat([t_ids, t_ids], dim=0)

                    eval_sched.set_timesteps(s_steps, device=device)
                    gen = torch.Generator(device=device).manual_seed(s_seed)
                    lat = torch.randn(
                        (1, unet.config.in_channels, sh // 8, sw // 8),
                        generator=gen,
                        device=device,
                        dtype=torch.bfloat16,
                    )
                    lat = lat * eval_sched.init_noise_sigma

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for t in eval_sched.timesteps:
                            lat_in = eval_sched.scale_model_input(torch.cat([lat, lat], dim=0), t)
                            noise_pred = unet(
                                lat_in,
                                t,
                                encoder_hidden_states=cond_embeds,
                                added_cond_kwargs={"text_embeds": cond_pooled, "time_ids": cond_time_ids},
                            ).sample
                            pred_uncond, pred_text = noise_pred.chunk(2)
                            pred = pred_uncond + s_cfg * (pred_text - pred_uncond)
                            lat = eval_sched.step(pred, t, lat).prev_sample

                    dec = vae.decode((lat.to(vae_dtype) / vae_scaling_factor)).sample
                    img_t = ((dec[0].float() / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
                    arr = img_t.permute(1, 2, 0).cpu().numpy()
                    out_name = f"{slug}_e{epoch_num:02d}_p{p_idx:02d}.png"
                    out_path = sample_dir / out_name
                    tmp_png = sample_dir / f".{out_name}.part"
                    pil_preview = Image.fromarray(arr, mode="RGB")
                    pil_preview.save(tmp_png, format="PNG")
                    tmp_png.replace(out_path)
                    rendered_previews.append(pil_preview)
                    emit_event(
                        {
                            "event": "sample_saved",
                            "epoch": epoch_num,
                            "filename": out_name,
                            "prompt_index": p_idx,
                        }
                    )
            if face_scorer is not None and rendered_previews:
                ep_score = face_scorer.score_previews(rendered_previews)
                if ep_score is not None:
                    epoch_face_scores[epoch_num] = ep_score
                    best_ep = select_recommended_best_epoch(epoch_face_scores)
                    scores_payload = {
                        "backend": face_scorer.backend,
                        "total_epochs": epochs,
                        "epoch_scores": {str(k): v for k, v in sorted(epoch_face_scores.items())},
                        "epoch_filenames": {str(k): v for k, v in sorted(epoch_saved_filenames.items())},
                        "recommended_best_epoch": best_ep,
                    }
                    scores_path = output_dir / "epoch_scores.json"
                    tmp_scores = output_dir / ".epoch_scores.json.part"
                    tmp_scores.write_text(json.dumps(scores_payload, indent=2), encoding="utf-8")
                    tmp_scores.replace(scores_path)
                    log_line(f"Epoch {epoch_num} face likeness score: {ep_score:.4f} (best so far: epoch {best_ep})")
                    emit_event(
                        {
                            "event": "epoch_scored",
                            "epoch": epoch_num,
                            "face_similarity": ep_score,
                            "epoch_scores": {str(k): v for k, v in sorted(epoch_face_scores.items())},
                            "recommended_best_epoch": best_ep,
                        }
                    )
        except Exception as exc:
            log_line(f"Per-epoch preview warning (non-fatal): {exc}")
        finally:
            try:
                vae.to(device="cpu")
            except Exception:
                pass
            torch.cuda.empty_cache()
            if was_unet_training:
                unet.train()
            if text_encoder is not None and not te_currently_frozen and not te_offloaded:
                text_encoder.train()
            if text_encoder_2 is not None and not te_currently_frozen and not te_offloaded:
                text_encoder_2.train()

    # ------------------------------------------------------------------
    # 7. High-Speed Training Loop (Zero Per-Step GPU Sync Stalls!)
    # ------------------------------------------------------------------
    emit_every = max(1, min(10, total_steps // 100))
    ema_loss: Optional[float] = None
    loss_accum = torch.zeros((), device=device, dtype=torch.float32)
    accum_count = 0
    t_train_start = time.perf_counter()
    t_last_emit = t_train_start
    steps_since_start = 0

    all_trainable_params = unet_params + te_params
    cap_rng = random.Random(seed + 99991)

    log_line(f"Starting Epoch {start_epoch}/{epochs} ({total_steps} total steps, emit every {emit_every} steps)")
    emit_event(
        {
            "event": "started",
            "total_steps": total_steps,
            "total_epochs": epochs,
            "gpu_name": gpu_name,
            "vram_total_gb": round(vram_total_gb, 1),
            "grad_checkpointing": use_grad_ckpt,
            "gpu_resident_cache": gpu_resident_cache,
            "optimizer": optimizer.__class__.__name__,
        }
    )

    stopped_early = False
    reached_max_steps = False
    last_stage_name = ""
    te_currently_frozen = not (train_te and bool(te_params))
    te_offloaded = text_encoder is None and text_encoder_2 is None

    for epoch in range(start_epoch, epochs + 1):
        ep_stage = _resolve_epoch_stage(
            routine=training_routine,
            epoch=epoch,
            total_epochs=epochs,
            base_tag_drop=tag_dropout_rate,
            base_cap_drop=caption_dropout_rate,
            base_shuffle=shuffle_tags,
            has_te=bool(te_params),
            te_freeze_ratio=te_freeze_ratio,
        )
        stage_state.update(ep_stage)

        cur_cap_drop = float(ep_stage["caption_dropout"])
        cur_tag_drop = float(ep_stage["tag_dropout"])
        cur_shuffle = bool(ep_stage["shuffle_tags"])

        # Apply TE freeze + cache + offload transition cleanly (frees VRAM & eliminates TE forward/backward!)
        want_te_frozen = bool(ep_stage["freeze_te"]) or not bool(te_params)
        if want_te_frozen and not te_currently_frozen:
            te_currently_frozen = True
            for p in te_params:
                p.requires_grad_(False)
                p.grad = None
            if text_encoder is not None:
                text_encoder.eval()
            if text_encoder_2 is not None:
                text_encoder_2.eval()
            # Pre-encode trained-TE embeddings + preview prompts, then offload TEs to CPU
            if not te_offloaded and text_encoder is not None and text_encoder_2 is not None:
                log_line(f"Epoch {epoch}/{epochs}: Freezing TEs — caching trained text embeddings and offloading CLIP-L/G from GPU...")
                n_variants = DEFAULT_CACHED_CAPTION_VARIANTS if (cur_shuffle or cur_tag_drop > 0.0) else 1
                var_rng = random.Random(seed + 4242 + epoch)
                ue, up = encode_prompt_batch([""], text_encoder, text_encoder_2, no_grad=True)
                target_dev = device if gpu_resident_cache else torch.device("cpu")
                uncond_te_cache = (ue[0].to(device=target_dev, dtype=torch.bfloat16), up[0].to(device=target_dev, dtype=torch.bfloat16))
                pad_token_embed = uncond_te_cache[0][-1].detach().clone()
                cached_variants: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
                for item in raw_items:
                    cap = item["caption"]
                    prompts_v = [cap]
                    for _ in range(n_variants - 1):
                        prompts_v.append(
                            augment_caption(
                                cap,
                                keep_tokens=keep_tokens,
                                shuffle_tags=cur_shuffle,
                                tag_dropout_rate=cur_tag_drop,
                                caption_dropout_rate=0.0,
                                rng=var_rng,
                            )
                        )
                    pe, po = encode_prompt_batch(prompts_v, text_encoder, text_encoder_2, no_grad=True)
                    cached_variants.append(
                        [
                            (pe[v].to(device=target_dev, dtype=torch.bfloat16), po[v].to(device=target_dev, dtype=torch.bfloat16))
                            for v in range(len(prompts_v))
                        ]
                    )
                te_cache = cached_variants
                if do_samples:
                    sample_te_cache = []
                    for sp in parsed_samples:
                        pos_e, pos_p = encode_prompt_batch([sp["prompt"]], text_encoder, text_encoder_2, no_grad=True)
                        neg_e, neg_p = encode_prompt_batch([sp["negative_prompt"]], text_encoder, text_encoder_2, no_grad=True)
                        sample_te_cache.append(
                            (
                                pos_e.to(torch.bfloat16).cpu(),
                                pos_p.to(torch.bfloat16).cpu(),
                                neg_e.to(torch.bfloat16).cpu(),
                                neg_p.to(torch.bfloat16).cpu(),
                            )
                        )
                # Keep frozen TE params registered in their optimizer param group.
                # Emptying the group (params = []) left the TE tensors behind in optimizer.state,
                # and Optimizer.state_dict() then raised KeyError(<param id>) on every later
                # save_resume_state() (mid-run stop or end of run). They are already
                # requires_grad=False with grad=None, and Adam/AdamW/AdamW8bit skip params whose
                # grad is None, so step() never touches them after the TEs move to CPU.
                clear_frozen_te_grads(te_params)
                text_encoder.to("cpu")
                text_encoder_2.to("cpu")
                te_offloaded = True
                gc.collect()
                torch.cuda.empty_cache()
                log_line("Text encoders frozen and offloaded to CPU (LoRA weights preserved for export).")
        elif not want_te_frozen and te_currently_frozen and not te_offloaded:
            te_currently_frozen = False
            for p in te_params:
                p.requires_grad_(True)
            if text_encoder is not None:
                text_encoder.train()
            if text_encoder_2 is not None:
                text_encoder_2.train()

        active_trainable_params = unet_params if te_currently_frozen else all_trainable_params

        if ep_stage["name"] != last_stage_name:
            last_stage_name = ep_stage["name"]
            log_line(
                f"Epoch {epoch}/{epochs} -> {last_stage_name} "
                f"(te_frozen={te_currently_frozen}, tag_drop={ep_stage['tag_dropout']:.2f}, "
                f"cap_drop={ep_stage['caption_dropout']:.2f}, polish={ep_stage['polish_mult']:.2f}x)"
            )
            emit_event({"event": "stage", "epoch": epoch, "stage": last_stage_name, "te_frozen": te_currently_frozen})

        batches = build_epoch_batches(epoch)
        optimizer.zero_grad(set_to_none=True)
        micro_in_accum = 0
        accum_loss_val = torch.zeros((), device=device, dtype=torch.float32)
        num_batches = len(batches)
        for b_idx, batch_idxs in enumerate(batches):
            if should_stop():
                stopped_early = True
                break

            # Assemble batch (already GPU-resident if cache < 2 GB!)
            has_face_masks = enable_face_loss_mask and all(latents_data[i].get("face_mask") is not None for i in batch_idxs)
            if gpu_resident_cache:
                latents = torch.stack([latents_data[i]["latent"] for i in batch_idxs], dim=0)
                time_ids = torch.stack([latents_data[i]["time_ids"] for i in batch_idxs], dim=0)
                face_masks = (
                    torch.stack([latents_data[i]["face_mask"] for i in batch_idxs], dim=0)
                    if has_face_masks
                    else None
                )
            else:
                latents = torch.stack([latents_data[i]["latent"] for i in batch_idxs], dim=0).to(device, non_blocking=True)
                time_ids = torch.stack([latents_data[i]["time_ids"] for i in batch_idxs], dim=0).to(device, non_blocking=True)
                face_masks = (
                    torch.stack([latents_data[i]["face_mask"] for i in batch_idxs], dim=0).to(device, non_blocking=True)
                    if has_face_masks
                    else None
                )

            bsz = latents.shape[0]
            if flip_aug:
                flip_flags = [cap_rng.random() < 0.5 for _ in range(bsz)]
                if any(flip_flags):
                    latents = latents.clone()
                    if face_masks is not None:
                        face_masks = face_masks.clone()
                    for fi, do_flip in enumerate(flip_flags):
                        if do_flip:
                            latents[fi] = torch.flip(latents[fi], dims=[-1])
                            if face_masks is not None:
                                face_masks[fi] = torch.flip(face_masks[fi], dims=[-1])

            if te_cache is not None and uncond_te_cache is not None:
                pe_list = []
                po_list = []
                for idx in batch_idxs:
                    if cur_cap_drop > 0.0 and cap_rng.random() < cur_cap_drop:
                        pe, po = uncond_te_cache
                    else:
                        vlist = te_cache[idx]
                        pe, po = vlist[cap_rng.randrange(len(vlist))]
                    pe_list.append(pe)
                    po_list.append(po)
                # Pad prompt_embeds with true CLIP pad-token hidden states (EOS for CLIP-L, 0 for CLIP-G)
                _pad_vec = pad_token_embed if pad_token_embed is not None else uncond_te_cache[0][-1]
                prompt_embeds = pad_prompt_embeds_batch(pe_list, _pad_vec)
                pooled_embeds = torch.stack(po_list, dim=0)
                if not gpu_resident_cache:
                    prompt_embeds = prompt_embeds.to(device, non_blocking=True)
                    pooled_embeds = pooled_embeds.to(device, non_blocking=True)
            else:
                # Live TE forward pass (switches to no_grad=True automatically when Stage 2+ freezes TE!)
                prompts = [
                    augment_caption(
                        raw_items[i]["caption"],
                        keep_tokens=keep_tokens,
                        shuffle_tags=cur_shuffle,
                        tag_dropout_rate=cur_tag_drop,
                        caption_dropout_rate=cur_cap_drop,
                        rng=cap_rng,
                    )
                    for i in batch_idxs
                ]
                prompt_embeds, pooled_embeds = encode_prompt_batch(
                    prompts, text_encoder, text_encoder_2, no_grad=te_currently_frozen  # type: ignore[arg-type]
                )

            # Sample noise & timesteps directly on GPU
            noise = torch.randn_like(latents)
            if noise_offset > 0.0:
                noise = noise + noise_offset * torch.randn(
                    (bsz, latents.shape[1], 1, 1), device=device, dtype=latents.dtype
                )
            if training_routine == "detail":
                # 80% low/mid noise [0, 550] for fine skin/eye texture, 20% full range for stability
                hi_detail = min(550, num_train_timesteps)
                t_biased = torch.randint(0, hi_detail, (bsz,), device=device, dtype=torch.long)
                t_full = torch.randint(0, num_train_timesteps, (bsz,), device=device, dtype=torch.long)
                mask = torch.rand((bsz,), device=device) < 0.80
                timesteps = torch.where(mask, t_biased, t_full)
            elif training_routine == "pose":
                # 80% mid/high noise [350, 999] for pose & composition structure, 20% full range
                lo_pose = min(350, max(0, num_train_timesteps - 1))
                t_biased = torch.randint(lo_pose, num_train_timesteps, (bsz,), device=device, dtype=torch.long)
                t_full = torch.randint(0, num_train_timesteps, (bsz,), device=device, dtype=torch.long)
                mask = torch.rand((bsz,), device=device) < 0.80
                timesteps = torch.where(mask, t_biased, t_full)
            else:
                timesteps = torch.randint(0, num_train_timesteps, (bsz,), device=device, dtype=torch.long)

            # Fast GPU-only add_noise using precomputed alphas_cumprod
            alpha_t = alphas_cumprod[timesteps].view(bsz, 1, 1, 1)
            sqrt_alpha = alpha_t.sqrt().to(latents.dtype)
            sqrt_one_minus_alpha = (1.0 - alpha_t).sqrt().to(latents.dtype)
            noisy_latents = add_ip_noise_gamma(latents, noise, sqrt_alpha, sqrt_one_minus_alpha, ip_noise_gamma=ip_noise_gamma)

            if pred_type == "v_prediction":
                target = sqrt_alpha * noise - sqrt_one_minus_alpha * latents
            else:
                target = noise

            added_cond_kwargs = {
                "text_embeds": pooled_embeds.to(torch.bfloat16),
                "time_ids": time_ids.to(torch.bfloat16),
            }

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=prompt_embeds.to(torch.bfloat16),
                    added_cond_kwargs=added_cond_kwargs,
                ).sample

            # Compute per-sample loss in fp32 (SNR-scheduled pseudo-Huber or MSE) + face weighting + Min-SNR Gamma
            if loss_type == "huber":
                per_elem = compute_pseudo_huber_loss(
                    model_pred,
                    target,
                    huber_c=huber_c,
                    huber_schedule=huber_schedule,
                    alphas_cumprod=alphas_cumprod,
                    timesteps=timesteps,
                )
            else:
                per_elem = F.mse_loss(model_pred.float(), target.float(), reduction="none")
            if face_masks is not None:
                per_elem = per_elem * face_masks.float()
            per_sample = per_elem.mean(dim=(1, 2, 3))

            if min_snr_gamma > 0.0:
                snr = alpha_t.view(bsz) / (1.0 - alpha_t.view(bsz)).clamp(min=1e-8)
                gamma_t = torch.full_like(snr, min_snr_gamma)
                if pred_type == "v_prediction":
                    snr_weight = torch.minimum(snr, gamma_t) / (snr + 1.0)
                else:
                    snr_weight = torch.minimum(snr, gamma_t) / snr.clamp(min=1e-8)
                per_sample = per_sample * snr_weight

            if sample_weights:
                item_weights = torch.tensor(
                    [float(raw_items[i].get("loss_weight", 1.0)) for i in batch_idxs],
                    device=device,
                    dtype=per_sample.dtype,
                )
                per_sample = per_sample * item_weights

            # Diffusion-DPO + SFT Anchor for paired (winner, loser) preference items
            if pref_dpo_pairs and any(raw_items[i].get("dpo_role") == "winner" for i in batch_idxs):
                dpo_losses = []
                for wi, w_idx in enumerate(batch_idxs):
                    e_pol_w = per_sample[wi]
                    l_idx = raw_items[w_idx].get("dpo_loser_idx")
                    if raw_items[w_idx].get("dpo_role") != "winner" or l_idx is None:
                        dpo_losses.append(e_pol_w)
                        continue
                    t_single = timesteps[wi : wi + 1]
                    alpha_single = alpha_t[wi : wi + 1]
                    sa_s = sqrt_alpha[wi : wi + 1]
                    soma_s = sqrt_one_minus_alpha[wi : wi + 1]
                    pe_s = prompt_embeds[wi : wi + 1].to(torch.bfloat16)
                    po_s = pooled_embeds[wi : wi + 1].to(torch.bfloat16)
                    snr_w_s = snr_weight[wi] if min_snr_gamma > 0.0 else torch.ones((), device=device, dtype=torch.float32)

                    # Loser latent & time_ids (run sequentially to handle differing buckets and 12-16GB VRAM)
                    l_lat = latents_data[l_idx]["latent"].unsqueeze(0)
                    l_tid = latents_data[l_idx]["time_ids"].unsqueeze(0)
                    l_fm = latents_data[l_idx].get("face_mask")
                    if not gpu_resident_cache:
                        l_lat = l_lat.to(device, non_blocking=True)
                        l_tid = l_tid.to(device, non_blocking=True)
                        if l_fm is not None:
                            l_fm = l_fm.to(device, non_blocking=True)
                    if l_fm is not None:
                        l_fm = l_fm.unsqueeze(0)

                    l_noise = torch.randn_like(l_lat)
                    l_noisy = add_ip_noise_gamma(l_lat, l_noise, sa_s, soma_s, ip_noise_gamma=ip_noise_gamma)
                    l_target = (sa_s * l_noise - soma_s * l_lat) if pred_type == "v_prediction" else l_noise
                    l_cond = {"text_embeds": po_s, "time_ids": l_tid.to(torch.bfloat16)}

                    def _scalar_err(pred_t: torch.Tensor, tgt_t: torch.Tensor, fm_t: Optional[torch.Tensor]) -> torch.Tensor:
                        if loss_type == "huber":
                            pe_e = compute_pseudo_huber_loss(
                                pred_t, tgt_t, huber_c=huber_c, huber_schedule=huber_schedule,
                                alphas_cumprod=alphas_cumprod, timesteps=t_single,
                            )
                        else:
                            pe_e = F.mse_loss(pred_t.float(), tgt_t.float(), reduction="none")
                        if fm_t is not None:
                            pe_e = pe_e * fm_t.float()
                        return pe_e.mean() * snr_w_s

                    # Policy error on loser (with grad)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred_pol_l = unet(l_noisy, t_single, encoder_hidden_states=pe_s, added_cond_kwargs=l_cond).sample
                    e_pol_l = _scalar_err(pred_pol_l, l_target, l_fm)

                    # Zero-VRAM reference errors on winner & loser (no_grad)
                    w_cond = {"text_embeds": po_s, "time_ids": time_ids[wi : wi + 1].to(torch.bfloat16)}
                    w_fm_s = face_masks[wi : wi + 1] if face_masks is not None else None
                    with torch.no_grad(), ZeroVramDpoReference(lora_modules, snapshot=dpo_ref_snapshot):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pred_ref_w = unet(noisy_latents[wi : wi + 1], t_single, encoder_hidden_states=pe_s, added_cond_kwargs=w_cond).sample
                            pred_ref_l = unet(l_noisy, t_single, encoder_hidden_states=pe_s, added_cond_kwargs=l_cond).sample
                    e_ref_w = _scalar_err(pred_ref_w, target[wi : wi + 1], w_fm_s)
                    e_ref_l = _scalar_err(pred_ref_l, l_target, l_fm)

                    l_tot, _, _, _ = compute_diffusion_dpo_loss(
                        e_pol_w, e_ref_w, e_pol_l, e_ref_l,
                        beta=25.0, sft_anchor_weight=0.5, diff_clamp=2.0,
                    )
                    dpo_losses.append(l_tot)
                loss = torch.stack(dpo_losses).mean()
            else:
                loss = per_sample.mean()

            window_start = b_idx - micro_in_accum
            cur_accum_target = min(grad_accum_steps, num_batches - window_start)
            (loss / float(max(1, cur_accum_target))).backward()
            accum_loss_val = accum_loss_val + loss.detach()
            micro_in_accum += 1

            if micro_in_accum < cur_accum_target:
                continue

            grad_norm_t = torch.nn.utils.clip_grad_norm_(active_trainable_params, max_norm=1.0)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if lora_ema is not None:
                lora_ema.update(ema_named_params)

            global_step += 1
            steps_since_start += 1
            loss_accum = loss_accum + (accum_loss_val / float(micro_in_accum))
            accum_count += 1
            accum_loss_val.zero_()
            micro_in_accum = 0

            now = time.perf_counter()
            if (
                accum_count >= emit_every
                or (now - t_last_emit) >= 1.5
                or global_step >= total_steps
            ):
                avg_loss = float((loss_accum / float(accum_count)).item())
                grad_norm = float(grad_norm_t.item()) if isinstance(grad_norm_t, torch.Tensor) else float(grad_norm_t)
                ema_loss = avg_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * avg_loss)
                loss_accum.zero_()
                accum_count = 0

                elapsed = max(1e-3, now - t_train_start)
                steps_per_sec = steps_since_start / elapsed
                step_ms = 1000.0 / max(1e-6, steps_per_sec)
                rem_steps = max(0, total_steps - global_step)
                eta_sec = rem_steps / max(1e-6, steps_per_sec)
                vram_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
                cur_lrs = lr_scheduler.get_last_lr()

                emit_event(
                    {
                        "event": "step",
                        "step": global_step,
                        "total_steps": total_steps,
                        "epoch": epoch,
                        "total_epochs": epochs,
                        "stage": stage_state["name"],
                        "loss": round(avg_loss, 5),
                        "ema_loss": round(ema_loss, 5),
                        "grad_norm": round(grad_norm, 4),
                        "unet_lr": cur_lrs[0] if cur_lrs else unet_lr,
                        "te_lr": cur_lrs[-1] if (group_kinds and group_kinds[-1] == "te" and len(cur_lrs) == len(group_kinds)) else 0.0,
                        "vram_gb": round(vram_gb, 2),
                        "step_ms": round(step_ms, 1),
                        "steps_per_sec": round(steps_per_sec, 2),
                        "eta_sec": round(eta_sec, 1),
                    }
                )
                t_last_emit = now

            if max_train_steps > 0 and global_step >= max_train_steps:
                reached_max_steps = True
                break

        if stopped_early:
            break

        # End of epoch: save Kohya-compatible LoRA (< 1s, LoRA tensors only!)
        is_final_save = reached_max_steps or (epoch == epochs)
        if is_final_save or (epoch % save_every == 0):
            fname = f"{output_slug}.safetensors" if is_final_save else f"{output_slug}-{epoch:06d}.safetensors"
            epoch_saved_filenames[epoch] = fname
            saved_path = export_kohya_lora(fname, epoch, global_step)
            size_mb = round(saved_path.stat().st_size / (1024 * 1024), 1)
            log_line(f"Saved epoch {epoch}/{epochs}: {saved_path.name} ({size_mb} MB)")
            emit_event(
                {
                    "event": "epoch_saved",
                    "epoch": epoch,
                    "filename": saved_path.name,
                    "size_mb": size_mb,
                }
            )

        if do_samples and (is_final_save or epoch % sample_every == 0):
            render_epoch_samples(epoch)

        if reached_max_steps:
            break

    if stopped_early:
        partial_name = f"{output_slug}-step{global_step:05d}.safetensors"
        saved_path = export_kohya_lora(partial_name, epoch, global_step)
        save_resume_state(epoch, global_step)
        size_mb = round(saved_path.stat().st_size / (1024 * 1024), 1)
        log_line(f"Stopped early cleanly — saved {saved_path.name} ({size_mb} MB) + resume_state.pt")
        emit_event(
            {
                "event": "stopped",
                "step": global_step,
                "filename": saved_path.name,
                "size_mb": size_mb,
            }
        )
    else:
        save_resume_state(epochs + 1, global_step)
        total_sec = time.perf_counter() - t_train_start
        log_line(f"Training completed in {total_sec:.1f}s ({global_step} steps, {global_step / max(1e-3, total_sec):.2f} it/s)")
        emit_event(
            {
                "event": "completed",
                "step": global_step,
                "total_steps": total_steps,
                "elapsed_sec": round(total_sec, 1),
            }
        )

    # Clean VRAM release before exit
    del unet, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Plinth Native SDXL/Pony LoRA Training Worker")
    parser.add_argument("--config", required=True, help="Path to JSON training config file")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    try:
        from app.services.lora_key_compat import format_runtime_versions
        print(f"[train_worker] Runtime versions: {format_runtime_versions()}", file=sys.stderr, flush=True)
    except Exception:
        pass
    try:
        rc = run_training(cfg)
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        emit_event({"event": "error", "message": str(exc)})
        sys.exit(1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
