"""CLIP-L LoRA key compatibility across transformers versions.

Starting with transformers 5.6, CLIPTextModel (SDXL CLIP-L and SD 1.5) is flattened:
embeddings, encoder and final_layer_norm sit directly on the model instead of under a
text_model wrapper. LoRA modules injected by walking named_modules() then get names such
as lora_te1_encoder_layers_0_... instead of the canonical Kohya names
lora_te1_text_model_encoder_layers_0_...

This module provides pure key normalization (no torch dependency) and an idempotent
file-level rewrite that writes canonical keys to a NEW file, never touching the original.
"""

from __future__ import annotations

import json
import os
import struct
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, TypeVar

CANONICAL_MARKER = "ss_te1_keys_canonicalized"

# Prefixes whose module path lost the "text_model." wrapper under flattened CLIPTextModel.
_TE_PREFIXES = ("lora_te1_", "lora_te_")
_FLAT_ROOTS = ("encoder_", "embeddings_", "final_layer_norm_")

T = TypeVar("T")


def canonical_lora_key(key: str) -> str:
    """Return the canonical (text_model-wrapped) spelling of a Kohya LoRA key.

    lora_te1_encoder_... -> lora_te1_text_model_encoder_... (same for lora_te_, SD 1.5).
    Keys that are already canonical, lora_te2_ keys, and UNet keys are returned unchanged.
    """
    for prefix in _TE_PREFIXES:
        if key.startswith(prefix):
            rest = key[len(prefix):]
            if rest.startswith(_FLAT_ROOTS):
                return prefix + "text_model_" + rest
            return key
    return key


def is_flattened_lora_key(key: str) -> bool:
    """True if the key uses the flattened (transformers 5) CLIP-L spelling."""
    return canonical_lora_key(key) != key


def canonicalize_lora_state(state: Mapping[str, T]) -> dict[str, T]:
    """Return a copy of a LoRA state dict with CLIP-L keys in canonical spelling.

    If both spellings of the same tensor exist, the canonical one wins.
    """
    out: dict[str, T] = {}
    for k, v in state.items():
        ck = canonical_lora_key(k)
        if ck in out and ck != k:
            continue
        out[ck] = v
    for k, v in state.items():
        if canonical_lora_key(k) == k:
            out[k] = v
    return out


def has_flattened_lora_keys(keys: Iterable[str]) -> bool:
    return any(is_flattened_lora_key(k) for k in keys)


def _read_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        hdr_len = struct.unpack("<Q", raw)[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    return header, 8 + hdr_len


def _canonical_output_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_canonical.safetensors")


def canonicalize_lora_file(path: "Path | str", output_path: "Optional[Path | str]" = None) -> Path:
    """Rewrite flattened CLIP-L LoRA keys to canonical names in a NEW .safetensors file.

    - Returns path unchanged (no file written) when every key is already canonical.
    - Otherwise writes <stem>_canonical.safetensors next to the original (or output_path),
      preserving tensor bytes and metadata and adding ss_te1_keys_canonicalized=1.
    - The original file is never modified or deleted.
    - Idempotent: running on an already-canonical (or previously rewritten) file returns
      the input path.
    - If the copy cannot be written next to the original (read-only directory), it is
      written under a cache directory instead.
    """
    src = Path(path)
    header, data_offset = _read_header(src)
    keys = [k for k in header.keys() if k != "__metadata__"]
    if not has_flattened_lora_keys(keys):
        return src

    canonical_present = {k for k in keys if canonical_lora_key(k) == k}
    rename: dict[str, str] = {}
    for k in keys:
        ck = canonical_lora_key(k)
        if ck != k and ck in canonical_present:
            # Canonical twin already present: keep it and drop the flattened copy.
            continue
        rename[k] = ck

    new_header: dict[str, Any] = {}
    metadata = dict(header.get("__metadata__") or {})
    metadata[CANONICAL_MARKER] = "1"
    new_header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    ordered = sorted(rename, key=lambda k: int(header[k]["data_offsets"][0]))
    chunks: list[tuple[int, int]] = []
    offset = 0
    for k in ordered:
        meta = dict(header[k])
        start, end = meta["data_offsets"]
        size = int(end) - int(start)
        meta["data_offsets"] = [offset, offset + size]
        new_header[rename[k]] = meta
        chunks.append((data_offset + int(start), size))
        offset += size

    hdr_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")

    if output_path is not None:
        candidates = [Path(output_path)]
    else:
        cache_root = Path(
            os.environ.get("PLINTH_LORA_CANONICAL_CACHE")
            or (Path(os.environ.get("TMPDIR", "/tmp")) / "plinth_lora_canonical")
        )
        candidates = [_canonical_output_path(src), cache_root / f"{src.stem}_canonical.safetensors"]

    last_exc: Optional[BaseException] = None
    for dst in candidates:
        if dst.resolve() == src.resolve():
            continue
        tmp = dst.with_name(f".{dst.name}.tmp.{uuid.uuid4().hex[:8]}")
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as fin, tmp.open("wb") as fout:
                fout.write(struct.pack("<Q", len(hdr_bytes)))
                fout.write(hdr_bytes)
                for start, size in chunks:
                    fin.seek(start)
                    remaining = size
                    while remaining > 0:
                        buf = fin.read(min(remaining, 8 * 1024 * 1024))
                        if not buf:
                            raise OSError(f"Unexpected end of file while copying tensors from {src}")
                        fout.write(buf)
                        remaining -= len(buf)
            os.replace(tmp, dst)
            return dst
        except OSError as exc:
            last_exc = exc
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    if last_exc is not None:
        raise last_exc
    return src


def canonical_lora_path_for_load(path: "Path | str") -> Path:
    """Best-effort: return a canonical-key copy for reading, or the input path on failure.

    In-memory key normalization on load still handles flattened keys, so a failure to
    write the copy is not fatal.
    """
    p = Path(path)
    try:
        return canonicalize_lora_file(p)
    except Exception:
        return p


def format_runtime_versions() -> str:
    """Return 'torch=..., transformers=..., diffusers=...' for worker startup logs."""
    import importlib

    parts = []
    for name in ("torch", "transformers", "diffusers"):
        try:
            mod = importlib.import_module(name)
            parts.append(f"{name}={getattr(mod, '__version__', 'unknown')}")
        except Exception:
            parts.append(f"{name}=unavailable")
    return ", ".join(parts)
