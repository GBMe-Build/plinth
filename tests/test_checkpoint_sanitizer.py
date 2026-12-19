"""Tests for the pre-training .safetensors checkpoint sanitizer."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import pytest

from app.services.checkpoint_sanitizer import (
    cached_clean_path,
    find_wrapped_keys,
    prepare_checkpoint_for_kohya,
    read_safetensors_header,
)
from app.services.training_plan import generate_training_toml

PREFIX = "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding"
WRAPPED_KEY = PREFIX + ".wrapped.weight"
CLEAN_KEY = PREFIX + ".weight"


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict | None = None) -> None:
    header: dict = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    blob = b""
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        blob += data
        offset += len(data)
    hb = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + blob)


def read_tensors(path: Path) -> tuple[dict, dict[str, bytes]]:
    header_len, header = read_safetensors_header(path)
    raw = path.read_bytes()
    data = raw[8 + header_len:]
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        out[k] = data[s:e]
    return header, out


OTHER = {
    "model.diffusion_model.input_blocks.0.0.weight": ("F16", [4, 2], bytes(range(16))),
    "conditioner.embedders.1.model.token_embedding.weight": ("F32", [3], b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c"),
    "first_stage_model.decoder.conv_in.bias": ("BF16", [2], b"\xaa\xbb\xcc\xdd"),
}
WRAPPED_BYTES = bytes((i * 7) % 256 for i in range(24))
CLEAN_BYTES = bytes((i * 3) % 256 for i in range(24))


def test_wrapped_only_key_is_renamed_and_bytes_preserved(tmp_path: Path) -> None:
    src = tmp_path / "RealTastic_Pro_V2.safetensors"
    tensors = {WRAPPED_KEY: ("F16", [3, 4], WRAPPED_BYTES), **OTHER}
    write_safetensors(src, tensors, metadata={"format": "pt"})
    src_before = src.read_bytes()

    logs: list[str] = []
    result = prepare_checkpoint_for_kohya(src, log=logs.append)

    cache = cached_clean_path(src)
    assert result == cache
    assert cache.parent.name == ".kohya_cache"
    assert cache.name == "RealTastic_Pro_V2.kohya_clean.safetensors"
    header, out = read_tensors(cache)
    assert WRAPPED_KEY not in out
    assert out[CLEAN_KEY] == WRAPPED_BYTES
    assert header[CLEAN_KEY]["dtype"] == "F16" and header[CLEAN_KEY]["shape"] == [3, 4]
    for k, (_, _, data) in OTHER.items():
        assert out[k] == data
    assert header["__metadata__"] == {"format": "pt"}
    assert not find_wrapped_keys(header)
    assert src.read_bytes() == src_before  # original untouched
    assert any("Sanitized checkpoint" in m for m in logs)
    assert not list(cache.parent.glob("*.tmp"))


def test_duplicate_wrapped_key_is_dropped(tmp_path: Path) -> None:
    src = tmp_path / "dup.safetensors"
    tensors = {CLEAN_KEY: ("F16", [3, 4], CLEAN_BYTES), WRAPPED_KEY: ("F16", [3, 4], WRAPPED_BYTES), **OTHER}
    write_safetensors(src, tensors)

    result = prepare_checkpoint_for_kohya(src)
    assert result == cached_clean_path(src)
    header, out = read_tensors(result)
    assert WRAPPED_KEY not in out
    assert out[CLEAN_KEY] == CLEAN_BYTES
    for k, (_, _, data) in OTHER.items():
        assert out[k] == data
    assert len(out) == 1 + len(OTHER)


def test_clean_checkpoint_returned_untouched_without_cache(tmp_path: Path) -> None:
    src = tmp_path / "clean.safetensors"
    write_safetensors(src, {CLEAN_KEY: ("F16", [3, 4], CLEAN_BYTES), **OTHER})
    before = src.read_bytes()
    assert prepare_checkpoint_for_kohya(src) == src
    assert src.read_bytes() == before
    assert not (tmp_path / ".kohya_cache").exists()


def test_cache_is_reused_without_rewriting(tmp_path: Path) -> None:
    src = tmp_path / "reuse.safetensors"
    write_safetensors(src, {WRAPPED_KEY: ("F16", [3, 4], WRAPPED_BYTES), **OTHER})
    first = prepare_checkpoint_for_kohya(src)
    mtime1 = first.stat().st_mtime_ns
    bytes1 = first.read_bytes()
    logs: list[str] = []
    second = prepare_checkpoint_for_kohya(src, log=logs.append)
    assert second == first
    assert second.stat().st_mtime_ns == mtime1
    assert second.read_bytes() == bytes1
    assert any("reusing cached clean copy" in m for m in logs)

    # Source updated later -> cache regenerated
    newer = src.stat().st_mtime + 10
    os.utime(src, (newer, newer))
    logs = []
    third = prepare_checkpoint_for_kohya(src, log=logs.append)
    assert third == first
    assert any("Sanitized checkpoint" in m for m in logs)  # stale cache was rebuilt
    assert not find_wrapped_keys(read_safetensors_header(third)[1])


def test_non_safetensors_or_missing_path_passthrough(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.ckpt"
    ckpt.write_bytes(b"not safetensors")
    assert prepare_checkpoint_for_kohya(ckpt) == ckpt
    missing = tmp_path / "missing.safetensors"
    assert prepare_checkpoint_for_kohya(missing) == missing


def test_corrupt_header_falls_back_to_original(tmp_path: Path) -> None:
    src = tmp_path / "bad.safetensors"
    src.write_bytes(b"\x01\x02")
    logs: list[str] = []
    assert prepare_checkpoint_for_kohya(src, log=logs.append) == src


def test_generated_files_readable_by_safetensors_library(tmp_path: Path) -> None:
    safetensors = pytest.importorskip("safetensors")
    from safetensors import safe_open

    src = tmp_path / "lib.safetensors"
    write_safetensors(src, {WRAPPED_KEY: ("F16", [3, 4], WRAPPED_BYTES), **OTHER})
    out = prepare_checkpoint_for_kohya(src)
    with safe_open(str(out), framework="np") as f:
        keys = set(f.keys())
    assert CLEAN_KEY in keys and WRAPPED_KEY not in keys


def test_training_toml_uses_override_and_has_no_clip_skip(tmp_path: Path) -> None:
    project = {"slug": "p", "base_model_path": "/models/orig.safetensors", "vae_mode": "baked"}
    plan = {
        "save_precision": "bf16", "mixed_precision": "bf16", "epochs": 10, "save_every_n_epochs": 1,
        "network_dim": 16, "network_alpha": 8, "unet_lr": 1e-4, "text_encoder_lr": 5e-5,
        "lr_scheduler": "cosine", "lr_scheduler_num_cycles": 1, "optimizer_type": "AdamW8bit",
        "min_snr_gamma": 5.0,
    }
    toml = generate_training_toml(project, plan, tmp_path / "dataset.toml", tmp_path / "out",
                                  pretrained_model_override="/models/.kohya_cache/orig.kohya_clean.safetensors")
    assert 'pretrained_model_name_or_path = "/models/.kohya_cache/orig.kohya_clean.safetensors"' in toml
    assert "clip_skip" not in toml
    toml2 = generate_training_toml(project, plan, tmp_path / "dataset.toml", tmp_path / "out")
    assert 'pretrained_model_name_or_path = "/models/orig.safetensors"' in toml2
