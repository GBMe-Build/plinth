"""Tests for CLIP-L LoRA key compatibility across transformers 4.x and 5.x."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from app.services import lora_key_compat as kc
from app.services.train_helpers import (
    load_kohya_lora_safetensors,
    load_starting_lora_into_modules,
    save_kohya_lora_safetensors,
)

CANON = "lora_te1_text_model_encoder_layers_0_self_attn_q_proj"
FLAT = "lora_te1_encoder_layers_0_self_attn_q_proj"
TE2 = "lora_te2_text_model_encoder_layers_0_self_attn_q_proj"
UNET = "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q"


def _lora_state(prefix: str) -> dict:
    return {
        f"{prefix}.lora_down.weight": torch.ones(2, 4),
        f"{prefix}.lora_up.weight": torch.ones(4, 2) * 2,
        f"{prefix}.alpha": torch.tensor(2.0),
    }


class _FakeModule:
    def __init__(self, kohya_name: str, export_key: str | None = None) -> None:
        self.kohya_name = kohya_name
        if export_key is not None:
            self.export_key = export_key
        self.lora_down = SimpleNamespace(weight=torch.zeros(2, 4))
        self.lora_up = SimpleNamespace(weight=torch.zeros(4, 2))
        self.rank = 2
        self.alpha = 2.0
        self.scale = 1.0


def test_key_normalization_round_trip_both_spellings():
    assert kc.canonical_lora_key(FLAT + ".lora_down.weight") == CANON + ".lora_down.weight"
    assert kc.canonical_lora_key(CANON + ".lora_down.weight") == CANON + ".lora_down.weight"
    assert kc.canonical_lora_key("lora_te_encoder_layers_1_mlp_fc1.alpha") == "lora_te_text_model_encoder_layers_1_mlp_fc1.alpha"
    assert kc.canonical_lora_key("lora_te1_embeddings_token_embedding.alpha") == "lora_te1_text_model_embeddings_token_embedding.alpha"
    for k in (TE2 + ".alpha", UNET + ".alpha", "lora_te1_text_model_final_layer_norm.alpha"):
        assert kc.canonical_lora_key(k) == k
    flat_state = {**_lora_state(FLAT), **_lora_state(TE2), **_lora_state(UNET)}
    canon_state = kc.canonicalize_lora_state(flat_state)
    assert set(canon_state) == {k for k in _lora_state(CANON)} | set(_lora_state(TE2)) | set(_lora_state(UNET))
    assert kc.canonicalize_lora_state(canon_state).keys() == canon_state.keys()
    # Canonical twin wins when both spellings are present.
    both = {**_lora_state(FLAT), CANON + ".alpha": torch.tensor(7.0)}
    assert float(kc.canonicalize_lora_state(both)[CANON + ".alpha"]) == 7.0


def test_trainer_export_key_is_canonical_for_te1():
    src = Path("app/services/native_train_worker.py").read_text(encoding="utf-8")
    assert 'elif prefix == "lora_te1":' in src
    assert "export_key = canonical_lora_key(kohya_name)" in src
    # Simulate the export-key rule for a flattened runtime module path.
    kohya_name = FLAT
    assert kc.canonical_lora_key(kohya_name) == CANON


@pytest.mark.parametrize("module_name,export", [(FLAT, CANON), (CANON, CANON), (FLAT, None)])
@pytest.mark.parametrize("file_prefix", [FLAT, CANON])
def test_continue_loader_accepts_both_spellings(module_name, export, file_prefix):
    mod = _FakeModule(module_name, export)
    state = _lora_state(file_prefix)
    loaded, snapshot = load_starting_lora_into_modules([mod], state)
    assert loaded == 1
    assert torch.equal(mod.lora_down.weight, torch.ones(2, 4))
    assert module_name in snapshot


def test_load_kohya_returns_canonical_keys_and_writes_copy(tmp_path):
    src = tmp_path / "v5style.safetensors"
    save_kohya_lora_safetensors(src, {**_lora_state(FLAT), **_lora_state(UNET)}, {"note": "x"})
    before = src.read_bytes()
    tensors, meta = load_kohya_lora_safetensors(src)
    assert f"{CANON}.lora_down.weight" in tensors
    assert f"{FLAT}.lora_down.weight" not in tensors
    assert src.read_bytes() == before
    copy = tmp_path / "v5style_canonical.safetensors"
    assert copy.is_file()
    _t, m2 = load_kohya_lora_safetensors(copy)
    assert m2.get(kc.CANONICAL_MARKER) == "1"
    assert m2.get("note") == "x"


def _raw_header(path: Path) -> dict:
    data = path.read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    return json.loads(data[8 : 8 + n])


def test_canonicalize_file_writes_new_file_and_is_idempotent(tmp_path):
    src = tmp_path / "epoch3.safetensors"
    save_kohya_lora_safetensors(src, {**_lora_state(FLAT), **_lora_state(TE2)}, {"ss_network_dim": "2"})
    before = src.read_bytes()
    out = kc.canonicalize_lora_file(src)
    assert out == tmp_path / "epoch3_canonical.safetensors"
    assert src.read_bytes() == before
    hdr = _raw_header(out)
    assert f"{CANON}.lora_up.weight" in hdr
    assert f"{FLAT}.lora_up.weight" not in hdr
    assert f"{TE2}.alpha" in hdr
    assert hdr["__metadata__"]["ss_network_dim"] == "2"
    assert hdr["__metadata__"][kc.CANONICAL_MARKER] == "1"
    t_src, _ = load_kohya_lora_safetensors(src)
    t_out, _ = load_kohya_lora_safetensors(out)
    for k in t_src:
        assert torch.equal(t_src[k], t_out[k])
    # Idempotent: canonical files return themselves and nothing new is written.
    listing = sorted(p.name for p in tmp_path.iterdir())
    assert kc.canonicalize_lora_file(out) == out
    assert kc.canonicalize_lora_file(src) == out
    assert sorted(p.name for p in tmp_path.iterdir()) == listing
    canon_src = tmp_path / "old.safetensors"
    save_kohya_lora_safetensors(canon_src, _lora_state(CANON))
    assert kc.canonicalize_lora_file(canon_src) == canon_src
    assert not (tmp_path / "old_canonical.safetensors").exists()


def test_canonicalize_falls_back_to_cache_dir_when_readonly(tmp_path, monkeypatch):
    d = tmp_path / "ro"
    d.mkdir()
    src = d / "x.safetensors"
    save_kohya_lora_safetensors(src, _lora_state(FLAT))
    monkeypatch.setenv("PLINTH_LORA_CANONICAL_CACHE", str(tmp_path / "cache"))
    d.chmod(0o555)
    try:
        out = kc.canonicalize_lora_file(src)
    finally:
        d.chmod(0o755)
    assert out.parent == tmp_path / "cache"
    assert f"{CANON}.alpha" in _raw_header(out)


def test_merge_reads_canonical_copy_for_v5_style_lora(tmp_path):
    from app.services import merge_worker

    a = tmp_path / "a.safetensors"
    b = tmp_path / "b.safetensors"
    save_kohya_lora_safetensors(a, {**_lora_state(FLAT), **_lora_state(UNET)})
    save_kohya_lora_safetensors(b, {**_lora_state(CANON), **_lora_state(UNET)})
    a_before, b_before = a.read_bytes(), b.read_bytes()
    out = tmp_path / "merged.safetensors"
    res = merge_worker.run_lora_merge({
        "lora_a": str(a), "lora_b": str(b), "weight_a": 0.5, "weight_b": 0.5,
        "output_path": str(out), "job_id": "t",
    })
    assert a.read_bytes() == a_before and b.read_bytes() == b_before
    merged, _ = load_kohya_lora_safetensors(out)
    te_prefixes = {k.rsplit(".", 2)[0] for k in merged if k.startswith("lora_te1_")}
    assert te_prefixes == {CANON}, (te_prefixes, res)
    assert (tmp_path / "a_canonical.safetensors").is_file()


def test_bake_matches_v5_style_lora(tmp_path):
    from app.services import merge_worker

    lora = tmp_path / "l.safetensors"
    save_kohya_lora_safetensors(lora, _lora_state(FLAT))
    ckpt = tmp_path / "m.safetensors"
    base = "conditioner.embedders.0.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight"
    save_kohya_lora_safetensors(ckpt, {base: torch.zeros(4, 4)})
    res = merge_worker.run_lora_bake({
        "checkpoint_path": str(ckpt), "lora_path": str(lora), "dry_run": True, "job_id": "t",
    })
    assert res["matched_modules"] == 1, res


def test_override_key_fallback_both_directions_and_warning(capsys):
    from app.services import native_worker as nw

    wrapped = {"text_model.encoder.layers.0.weight", "text_model.final_layer_norm.weight"}
    flat = {"encoder.layers.0.weight", "final_layer_norm.weight"}

    # safetensors is not installed in the web venv; stub load_file.
    import sys
    import types

    stub = types.ModuleType("safetensors.torch")
    pkg = types.ModuleType("safetensors")
    holder = {}
    stub.load_file = lambda path, device="cpu": holder["sd"]
    sys.modules.setdefault("safetensors", pkg)
    sys.modules["safetensors.torch"] = stub

    def apply(file_keys, target):
        holder["sd"] = {k: torch.ones(2) for k in file_keys}
        seen = {}

        class TE:
            def state_dict(self):
                return {k: None for k in target}

            def load_state_dict(self, sd, strict=False):
                seen.update(sd)

            def to(self, **kw):
                return self

        pipe = SimpleNamespace(text_encoder=TE(), text_encoder_2=None)
        ok = nw._apply_text_encoder_override(pipe, "te.safetensors", "te1", "cpu", torch.float32)
        return ok, set(seen)

    ok, seen = apply(wrapped, flat)  # standard file -> flattened v5 target
    assert ok and seen == flat
    ok, seen = apply(flat, wrapped)  # flattened file -> wrapped v4 target
    assert ok and seen == wrapped
    ok, seen = apply(wrapped, wrapped)
    assert ok and seen == wrapped
    ok, seen = apply({"unrelated.weight"}, wrapped)
    assert not ok and not seen
    assert "matched 0 of" in capsys.readouterr().err


def _encode_sd15(text_encoder):
    from app.services.native_worker import NativeWorker

    fn = None
    for name in dir(NativeWorker):
        if "clip" in name.lower() and "chunk" in name.lower():
            fn = getattr(NativeWorker, name)
    assert fn is not None
    chunks = [([1, 2, 3], [1.0, 1.0, 1.0], True)]
    return fn(chunks, text_encoder, arch="sd15", clip_skip=1, return_pooled=False)


class _LN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([2.0, 3.0]))

    def forward(self, x):
        return x * self.weight


class _FakeTE:
    def __init__(self, wrapped: bool):
        hs = (torch.ones(1, 3, 2), torch.ones(1, 3, 2) * 4)
        self._out = SimpleNamespace(hidden_states=hs, last_hidden_state=hs[-1])
        if wrapped:
            self.text_model = SimpleNamespace(final_layer_norm=_LN())
        else:
            self.final_layer_norm = _LN()
        self.device = "cpu"

    def __call__(self, ids, output_hidden_states=True):
        return self._out


def test_sd15_final_layer_norm_fallback():
    wrapped = _encode_sd15(_FakeTE(True))
    flat = _encode_sd15(_FakeTE(False))
    w = wrapped[0] if isinstance(wrapped, tuple) else wrapped
    f = flat[0] if isinstance(flat, tuple) else flat
    if isinstance(w, list):
        w, f = w[0], f[0]
    assert torch.allclose(torch.as_tensor(w).float(), torch.as_tensor(f).float())
    assert torch.allclose(torch.as_tensor(f).float(), torch.tensor([8.0, 12.0]).expand(1, 3, 2))


def test_runtime_version_string():
    s = kc.format_runtime_versions()
    assert "torch=" in s and "transformers=" in s and "diffusers=" in s
    assert "transformers=unavailable" in s
    for f in ("app/services/native_worker.py", "app/services/native_train_worker.py", "app/services/experimental_worker.py"):
        assert "format_runtime_versions()" in Path(f).read_text(encoding="utf-8")


def test_hf_transfer_flag_removed():
    assert "HF_HUB_ENABLE_HF_TRANSFER" not in Path("app/services/captions.py").read_text(encoding="utf-8")

