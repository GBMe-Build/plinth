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
    assert cache.name == "RealTastic_Pro_V2.kohya_clean_v2.safetensors"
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


# ---------------------------------------------------------------------------
# v2: Text Encoder 2 (OpenCLIP-G) stray keys
# ---------------------------------------------------------------------------

TE2 = "conditioner.embedders.1.model."
TE2_CANON = TE2 + "token_embedding.weight"
TE2_WRAPPED_HF = TE2 + "transformer.text_model.embeddings.token_embedding.wrapped.weight"
TE2_HF = TE2 + "transformer.text_model.embeddings.token_embedding.weight"
TE2_DOUBLE = TE2 + "transformer.text_model.embeddings.embeddings.token_embedding.weight"
TE2_BYTES = bytes((i * 11) % 256 for i in range(20))


def kohya_convert_te2_key(key: str):
    """Python port of kohya-ss/sd-scripts library/sdxl_model_util.py
    convert_sdxl_text_encoder_2_checkpoint.convert_key (main branch, Dec 2026)."""
    P = "conditioner.embedders.1.model."
    key = key.replace(P + "transformer.", "text_model.encoder.")
    key = key.replace(P, "text_model.")
    if "resblocks" in key:
        key = key.replace(".resblocks.", ".layers.")
        if ".ln_" in key:
            key = key.replace(".ln_", ".layer_norm")
        elif ".mlp." in key:
            key = key.replace(".c_fc.", ".fc1.")
            key = key.replace(".c_proj.", ".fc2.")
        elif ".attn.out_proj" in key:
            key = key.replace(".attn.out_proj.", ".self_attn.out_proj.")
        elif ".attn.in_proj" in key:
            key = None
        else:
            raise ValueError(f"unexpected key in SD: {key}")
    elif ".positional_embedding" in key:
        key = key.replace(".positional_embedding", ".embeddings.position_embedding.weight")
    elif ".text_projection" in key:
        key = key.replace("text_model.text_projection", "text_projection.weight")
    elif ".logit_scale" in key:
        key = None
    elif ".token_embedding" in key:
        key = key.replace(".token_embedding.weight", ".embeddings.token_embedding.weight")
    elif ".ln_final" in key:
        key = key.replace(".ln_final", ".final_layer_norm")
    elif ".embeddings.position_ids" in key:
        key = None
    return key


TE2_NORMAL = {
    TE2 + "positional_embedding": ("F16", [2, 2], b"\x01" * 8),
    TE2 + "text_projection": ("F16", [2, 2], b"\x02" * 8),
    TE2 + "ln_final.weight": ("F16", [2], b"\x03" * 4),
    TE2 + "ln_final.bias": ("F16", [2], b"\x04" * 4),
    TE2 + "logit_scale": ("F16", [], b"\x05\x06"),
    TE2 + "transformer.resblocks.0.ln_1.weight": ("F16", [2], b"\x07" * 4),
    TE2 + "transformer.resblocks.0.attn.in_proj_weight": ("F16", [6, 2], b"\x08" * 24),
    TE2 + "transformer.resblocks.0.mlp.c_fc.weight": ("F16", [2, 2], b"\x09" * 8),
}


def _kohya_te2_outputs(path: Path) -> list:
    _, tensors = read_tensors(path)
    return [kohya_convert_te2_key(k) for k in tensors if k.startswith(TE2)]


def test_kohya_te2_conversion_explains_reported_error() -> None:
    # The v1 sanitizer unwrapped this key into a HF-style name that Kohya mis-maps.
    assert kohya_convert_te2_key(TE2_HF) == "text_model.encoder.text_model.embeddings.embeddings.token_embedding.weight"
    assert kohya_convert_te2_key(TE2_CANON) == "text_model.embeddings.token_embedding.weight"


def test_te2_wrapped_hf_key_with_canonical_present_is_dropped(tmp_path: Path) -> None:
    src = tmp_path / "RealTastic_Pro_V2.safetensors"
    write_safetensors(src, {
        WRAPPED_KEY: ("F16", [3, 4], WRAPPED_BYTES),
        TE2_CANON: ("F16", [5, 2], TE2_BYTES),
        TE2_WRAPPED_HF: ("F16", [5, 2], TE2_BYTES),
        **TE2_NORMAL,
        "model.diffusion_model.input_blocks.0.0.weight": ("F16", [4, 2], bytes(range(16))),
    })
    logs: list[str] = []
    out = prepare_checkpoint_for_kohya(src, log=logs.append)
    assert out == cached_clean_path(src) and out.name.endswith(".kohya_clean_v2.safetensors")
    _, t = read_tensors(out)
    assert TE2_WRAPPED_HF not in t and TE2_HF not in t
    assert t[TE2_CANON] == TE2_BYTES
    assert t[CLEAN_KEY] == WRAPPED_BYTES and WRAPPED_KEY not in t
    for k, (_, _, data) in TE2_NORMAL.items():
        assert t[k] == data
    mapped = _kohya_te2_outputs(out)
    assert "text_model.embeddings.token_embedding.weight" in mapped
    assert not any(m and ("encoder.text_model" in m or "embeddings.embeddings" in m) for m in mapped)
    assert any("dropped: " + TE2_WRAPPED_HF in m for m in logs)
    assert any("renamed: " + WRAPPED_KEY in m for m in logs)


def test_te2_unwrapped_hf_key_without_canonical_is_remapped(tmp_path: Path) -> None:
    src = tmp_path / "te2_remap.safetensors"
    write_safetensors(src, {TE2_HF: ("F16", [5, 2], TE2_BYTES), **TE2_NORMAL})
    out = prepare_checkpoint_for_kohya(src)
    assert out != src
    _, t = read_tensors(out)
    assert TE2_HF not in t
    assert t[TE2_CANON] == TE2_BYTES
    assert kohya_convert_te2_key(TE2_CANON) in _kohya_te2_outputs(out)


def test_te2_double_embeddings_duplicate_dropped(tmp_path: Path) -> None:
    src = tmp_path / "te2_double.safetensors"
    write_safetensors(src, {TE2_CANON: ("F16", [5, 2], TE2_BYTES), TE2_DOUBLE: ("F16", [5, 2], TE2_BYTES), **TE2_NORMAL})
    out = prepare_checkpoint_for_kohya(src)
    _, t = read_tensors(out)
    assert TE2_DOUBLE not in t and t[TE2_CANON] == TE2_BYTES


def test_v1_cache_is_ignored_and_removed(tmp_path: Path) -> None:
    from app.services.checkpoint_sanitizer import legacy_clean_path

    src = tmp_path / "legacy.safetensors"
    write_safetensors(src, {TE2_CANON: ("F16", [5, 2], TE2_BYTES), TE2_WRAPPED_HF: ("F16", [5, 2], TE2_BYTES)})
    legacy = legacy_clean_path(src)
    legacy.parent.mkdir()
    # v1 output: wrapped removed, leaving the HF-style TE2 key
    write_safetensors(legacy, {TE2_CANON: ("F16", [5, 2], TE2_BYTES), TE2_HF: ("F16", [5, 2], TE2_BYTES)})
    out = prepare_checkpoint_for_kohya(src)
    assert out == cached_clean_path(src)
    assert not legacy.exists()
    _, t = read_tensors(out)
    assert TE2_HF not in t and TE2_WRAPPED_HF not in t


def test_standard_sdxl_checkpoint_untouched(tmp_path: Path) -> None:
    src = tmp_path / "standard.safetensors"
    write_safetensors(src, {CLEAN_KEY: ("F16", [3, 4], CLEAN_BYTES), TE2_CANON: ("F16", [5, 2], TE2_BYTES), **TE2_NORMAL})
    assert prepare_checkpoint_for_kohya(src) == src
    assert not (tmp_path / ".kohya_cache").exists()
