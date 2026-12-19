"""Fast, safe pre-training sanitizer for SDXL .safetensors checkpoints.

Some SDXL checkpoints (e.g. saved by trainers that wrap embedding layers) store
CLIP token embeddings as "...token_embedding.wrapped.weight". Kohya's
CLIPTextModelWrapper rejects those keys:

    RuntimeError: Error(s) in loading state_dict for CLIPTextModelWrapper:
        Unexpected key(s) in state_dict: "text_model.embeddings.token_embedding.wrapped.weight".

This module reads only the safetensors JSON header (a few KB) to detect such
keys. If none exist, the original checkpoint is used unchanged. Otherwise a
sanitized copy is streamed into "<checkpoint_dir>/.kohya_cache/" (hidden from
Forge Neo's checkpoint dropdown) without loading the tensors into memory.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any, Callable, Optional

WRAPPED = ".wrapped."
CACHE_DIR_NAME = ".kohya_cache"
CHUNK_SIZE = 4 * 1024 * 1024
MAX_HEADER_BYTES = 100 * 1024 * 1024


def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Return (header_len, header_dict) by reading only the JSON header."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Not a safetensors file (too small): {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len <= 0 or header_len > MAX_HEADER_BYTES:
            raise ValueError(f"Invalid safetensors header length in {path}")
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header in {path}")
    header = json.loads(header_bytes)
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header in {path}")
    return header_len, header


def find_wrapped_keys(header: dict[str, Any]) -> list[str]:
    return [k for k in header if k != "__metadata__" and WRAPPED in k]


def _tensor_keys(header: dict[str, Any]) -> list[str]:
    return [k for k in header if k != "__metadata__"]


def cached_clean_path(src: Path) -> Path:
    return src.parent / CACHE_DIR_NAME / f"{src.stem}.kohya_clean.safetensors"


def _cache_is_valid(cache: Path, src: Path) -> bool:
    try:
        if not cache.is_file() or cache.stat().st_mtime < src.stat().st_mtime:
            return False
        _, header = read_safetensors_header(cache)
        return not find_wrapped_keys(header)
    except Exception:
        return False


def write_sanitized_safetensors(src: Path, dest: Path) -> dict[str, Any]:
    """Stream-rewrite src to dest, renaming or dropping '.wrapped.' keys.

    - ".wrapped." key whose clean name already exists -> dropped (duplicate).
    - ".wrapped." key whose clean name does not exist -> renamed, bytes kept.
    Tensor bytes, dtypes, shapes and __metadata__ are preserved exactly.
    Writes to a .tmp file and atomically replaces dest.
    """
    header_len, header = read_safetensors_header(src)
    data_start = 8 + header_len
    original_keys = set(_tensor_keys(header))

    new_header: dict[str, Any] = {}
    if "__metadata__" in header:
        new_header["__metadata__"] = header["__metadata__"]

    kept: list[tuple[str, int, int]] = []  # (new_key, old_start, old_end)
    renamed: list[str] = []
    dropped: list[str] = []
    planned_names: set[str] = set()

    for key in _tensor_keys(header):
        info = header[key]
        start, end = info["data_offsets"]
        new_key = key
        if WRAPPED in key:
            clean_key = key.replace(WRAPPED, ".")
            if clean_key in original_keys or clean_key in planned_names:
                dropped.append(key)
                continue
            new_key = clean_key
            renamed.append(key)
        if new_key in planned_names:
            dropped.append(key)
            continue
        planned_names.add(new_key)
        kept.append((new_key, int(start), int(end)))
        new_header[new_key] = {
            "dtype": info["dtype"],
            "shape": info["shape"],
            "data_offsets": [0, 0],
        }

    offset = 0
    for new_key, start, end in kept:
        size = end - start
        new_header[new_key]["data_offsets"] = [offset, offset + size]
        offset += size

    header_bytes = json.dumps(new_header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8  # keep tensor data 8-byte aligned
    header_bytes += b" " * pad

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".{os.getpid()}.tmp")
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            fout.write(struct.pack("<Q", len(header_bytes)))
            fout.write(header_bytes)
            for _, start, end in kept:
                fin.seek(data_start + start)
                remaining = end - start
                while remaining > 0:
                    chunk = fin.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        raise ValueError(f"Unexpected end of file while reading {src}")
                    fout.write(chunk)
                    remaining -= len(chunk)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    return {"renamed": renamed, "dropped": dropped, "kept": len(kept)}


def prepare_checkpoint_for_kohya(
    checkpoint_path: str | Path,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    """Return a checkpoint path Kohya can load, sanitizing '.wrapped.' keys if needed."""

    def _log(msg: str) -> None:
        if log:
            log(msg)

    src = Path(checkpoint_path) if checkpoint_path else None
    if not src or not src.is_file() or src.suffix.lower() != ".safetensors":
        return Path(checkpoint_path) if checkpoint_path else Path("")

    try:
        _, header = read_safetensors_header(src)
    except Exception as exc:
        _log(f"[Studio] Could not inspect checkpoint header ({exc}); using original checkpoint.")
        return src

    wrapped = find_wrapped_keys(header)
    if not wrapped:
        return src

    cache = cached_clean_path(src)
    if _cache_is_valid(cache, src):
        _log(
            f"[Studio] Checkpoint has {len(wrapped)} incompatible '.wrapped.' CLIP key(s); "
            f"reusing cached clean copy: {cache}"
        )
        return cache

    try:
        result = write_sanitized_safetensors(src, cache)
    except Exception as exc:
        _log(f"[Studio] WARNING: could not write sanitized checkpoint ({exc}); using original checkpoint.")
        return src

    _log(
        f"[Studio] Sanitized checkpoint: renamed {len(result['renamed'])} and dropped "
        f"{len(result['dropped'])} '.wrapped.' key(s). Training with cached clean copy: {cache}"
    )
    return cache
