"""Section 4 (Merge Polish) regression tests.

1. classify_sdxl_key SuperMerger / Neo Merger parity (BASE = text encoders,
   time_embed/label_emb -> IN00, out.* -> OUT08).
2. LoRA + LoRA merge across mismatched ranks (linear + conv2d).
3. Tucker lora_mid conv merge.
4. DoRA dora_scale merge & preservation.
5. LoKr merge & preservation.
6. Warning on exotic / incompatible tensors.

The test venv has no numpy, so dense deltas are reconstructed here in pure Python
from the written safetensors (struct-based reader shared with test_merge_phase1).
"""

from __future__ import annotations

import json
import random
import struct
from pathlib import Path

import pytest

from app.services.merge_catalog import SDXL_BLOCK_IDS, classify_sdxl_key
from app.services.merge_jobs import run_worker_sync
from tests.test_merge_phase1 import read_f32_tensors, write_synthetic_safetensors

# ---------------------------------------------------------------------------
# Pure-Python tensor helpers
# ---------------------------------------------------------------------------


def _rand(rng: random.Random, shape: tuple[int, ...]) -> list:
    if len(shape) == 1:
        return [rng.uniform(-1.0, 1.0) for _ in range(shape[0])]
    return [_rand(rng, shape[1:]) for _ in range(shape[0])]


def _flat(x) -> list[float]:
    if isinstance(x, list):
        out: list[float] = []
        for v in x:
            out.extend(_flat(v))
        return out
    return [float(x)]


def _reshape(flat: list[float], shape: list[int]):
    if len(shape) <= 1:
        return list(flat)
    step = len(flat) // shape[0]
    return [_reshape(flat[i * step:(i + 1) * step], shape[1:]) for i in range(shape[0])]


def _shape(x) -> tuple[int, ...]:
    s = []
    while isinstance(x, list):
        s.append(len(x))
        x = x[0]
    return tuple(s)


def _matmul(a: list, b: list) -> list:
    bt = list(zip(*b))
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def _kron(a: list, b: list) -> list:
    out = []
    for ra in a:
        rows = [[] for _ in b]
        for va in ra:
            for i, rb in enumerate(b):
                rows[i].extend(va * vb for vb in rb)
        out.extend(rows)
    return out


def _kron_conv(w1: list, w2: list) -> list:
    """LyCORIS make_kron for conv: w1 (a, b), w2 (c, d, kh, kw) -> (a*c, b*d, kh, kw)."""
    a, b = len(w1), len(w1[0])
    c, d = len(w2), len(w2[0])
    kh, kw = len(w2[0][0]), len(w2[0][0][0])
    out = [[[[0.0] * kw for _ in range(kh)] for _ in range(b * d)] for _ in range(a * c)]
    for i in range(a):
        for j in range(b):
            for p in range(c):
                for q in range(d):
                    for y in range(kh):
                        for x in range(kw):
                            out[i * c + p][j * d + q][y][x] = w1[i][j] * w2[p][q][y][x]
    return out


def _add_scaled(acc, a, wa: float, b, wb: float):
    if isinstance(acc, list):
        return [_add_scaled(x, y, wa, z, wb) for x, y, z in zip(acc, a, b)]
    return wa * a + wb * b


def _max_abs_diff(a, b) -> float:
    fa, fb = _flat(a), _flat(b)
    assert len(fa) == len(fb), (len(fa), len(fb))
    return max(abs(x - y) for x, y in zip(fa, fb))


def _write(path: Path, tensors: dict[str, object]) -> Path:
    spec = {k: (list(_shape(v)), _flat(v), "F32") for k, v in tensors.items()}
    return write_synthetic_safetensors(path, spec)


def _header(path: Path) -> dict:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(hlen))


def _read(path: Path) -> dict[str, object]:
    flat, _ = read_f32_tensors(path)
    hdr = _header(path)
    return {k: _reshape(v, hdr[k]["shape"]) for k, v in flat.items()}


def _module_delta(path: Path, prefix: str):
    """Reconstruct the dense delta of a module in a merged LoRA file."""
    t = _read(path)
    dk = f"{prefix}.lora_down.weight"
    if dk in t:
        down, up = t[dk], t[f"{prefix}.lora_up.weight"]
        rank = len(down)
        alpha = t.get(f"{prefix}.alpha")
        scale = (alpha[0] / rank) if alpha else 1.0
        if f"{prefix}.lora_mid.weight" in t:
            mid = t[f"{prefix}.lora_mid.weight"]
            up2 = [[u[0][0] for u in row] for row in up]  # (o, r_out, 1, 1) -> (o, r_out)
            dn2 = [[d[0][0] for d in row] for row in down]  # (r_in, i, 1, 1) -> (r_in, i)
            o, i = len(up2), len(dn2[0])
            kh, kw = len(mid[0][0]), len(mid[0][0][0])
            res = [[[[0.0] * kw for _ in range(kh)] for _ in range(i)] for _ in range(o)]
            for oo in range(o):
                for ii in range(i):
                    for y in range(kh):
                        for x in range(kw):
                            res[oo][ii][y][x] = scale * sum(
                                up2[oo][a] * mid[a][b][y][x] * dn2[b][ii]
                                for a in range(len(mid)) for b in range(len(mid[0]))
                            )
            return res
        if isinstance(down[0][0], list):  # conv2d
            o, i = len(up), len(down[0])
            kh, kw = len(down[0][0]), len(down[0][0][0])
            up2 = [[up[oo][r][0][0] for r in range(rank)] for oo in range(o)]
            dn2 = [[down[r][ii][y][x] for ii in range(i) for y in range(kh) for x in range(kw)] for r in range(rank)]
            prod = _matmul(up2, dn2)
            return _reshape([scale * v for v in _flat(prod)], [o, i, kh, kw])
        prod = _matmul(up, down)
        return [[scale * v for v in row] for row in prod]
    # LoKr preserved as-is
    if f"{prefix}.lokr_w1" in t:
        w1 = t[f"{prefix}.lokr_w1"]
    else:
        w1 = _matmul(t[f"{prefix}.lokr_w1_a"], t[f"{prefix}.lokr_w1_b"])
    if f"{prefix}.lokr_w2" in t:
        w2 = t[f"{prefix}.lokr_w2"]
        rank = len(w2)
    else:
        w2 = _matmul(t[f"{prefix}.lokr_w2_a"], t[f"{prefix}.lokr_w2_b"])
        rank = len(t[f"{prefix}.lokr_w2_a"][0])
    alpha = t.get(f"{prefix}.alpha")
    scale = (alpha[0] / rank) if alpha else 1.0
    return [[scale * v for v in row] for row in _kron(w1, w2)]


def _merge(tmp_path: Path, a: dict, b: dict, wa: float, wb: float, name: str = "merged", **extra) -> tuple[Path, dict]:
    pa = _write(tmp_path / f"{name}_a.safetensors", a)
    pb = _write(tmp_path / f"{name}_b.safetensors", b)
    out = tmp_path / f"{name}.safetensors"
    cfg = {
        "operation": "lora_merge",
        "lora_a": str(pa),
        "lora_b": str(pb),
        "weight_a": wa,
        "weight_b": wb,
        "output_path": str(out),
        "precision": "fp32",
    }
    cfg.update(extra)
    return out, run_worker_sync(cfg)


# ---------------------------------------------------------------------------
# 1. SuperMerger / Neo Merger block mapping parity
# ---------------------------------------------------------------------------


def test_classify_sdxl_key_supermerger_parity() -> None:
    # time_embed / label_emb -> IN00 (checkpoint, Kohya flattened, Diffusers aliases)
    for k in (
        "model.diffusion_model.time_embed.0.weight",
        "model.diffusion_model.time_embed.2.bias",
        "model.diffusion_model.label_emb.0.0.weight",
        "model.diffusion_model.label_emb.0.2.bias",
        "lora_unet_time_embed_0.lora_down.weight",
        "lora_unet_label_emb_0_0.lora_up.weight",
        "unet.time_embedding.linear_1.weight",
        "unet.add_embedding.linear_1.weight",
    ):
        assert classify_sdxl_key(k) == "IN00", k

    # out.* final output projection -> OUT08
    for k in (
        "model.diffusion_model.out.0.weight",
        "model.diffusion_model.out.0.bias",
        "model.diffusion_model.out.2.weight",
        "model.diffusion_model.out.2.bias",
        "lora_unet_out_0.lora_down.weight",
        "lora_unet_out_2.lora_up.weight",
        "unet.conv_out.weight",
        "unet.conv_norm_out.weight",
    ):
        assert classify_sdxl_key(k) == "OUT08", k

    # BASE -> CLIP-L / CLIP-G text encoders
    for k in (
        "conditioner.embedders.0.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight",
        "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight",
        "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight",
        "lora_te1_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight",
        "lora_te2_text_model_encoder_layers_0.alpha",
        "lora_te_text_model_encoder_layers_3_mlp_fc1.lora_up.weight",
        "text_encoder.text_model.encoder.layers.1.mlp.fc2.weight",
        "text_encoder_2.text_model.encoder.layers.1.mlp.fc2.weight",
    ):
        assert classify_sdxl_key(k) == "BASE", k

    # IN00-IN08, MID, OUT00-OUT08 unchanged
    for i in range(9):
        assert classify_sdxl_key(f"model.diffusion_model.input_blocks.{i}.0.weight") == f"IN{i:02d}"
        assert classify_sdxl_key(f"model.diffusion_model.output_blocks.{i}.1.weight") == f"OUT{i:02d}"
        assert classify_sdxl_key(f"lora_unet_input_blocks_{i}_0.lora_down.weight") == f"IN{i:02d}"
        assert classify_sdxl_key(f"lora_unet_output_blocks_{i}_0.lora_up.weight") == f"OUT{i:02d}"
    assert classify_sdxl_key("model.diffusion_model.middle_block.1.weight") == "MID"
    assert classify_sdxl_key("lora_unet_middle_block_1.lora_down.weight") == "MID"
    # Diffusers naming
    assert classify_sdxl_key("lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn2_to_out_0.lora_up.weight") == "IN01"
    assert classify_sdxl_key("lora_unet_up_blocks_2_resnets_1.lora_up.weight") == "OUT07"
    # VAE stays separate
    assert classify_sdxl_key("first_stage_model.encoder.conv_in.weight") == "VAE"
    assert set(SDXL_BLOCK_IDS) >= {"BASE", "IN00", "M00".replace("M00", "MID"), "OUT08"}


def _ckpt(path: Path, values: dict[str, float]) -> Path:
    return write_synthetic_safetensors(
        path, {k: ([2, 2], [v] * 4, "F32") for k, v in values.items()}
    )


def test_blocks_mode_base_slider_controls_text_encoders(tmp_path: Path) -> None:
    keys = {
        "time": "model.diffusion_model.time_embed.0.weight",
        "label": "model.diffusion_model.label_emb.0.0.weight",
        "out": "model.diffusion_model.out.2.weight",
        "in00": "model.diffusion_model.input_blocks.0.0.weight",
        "out08": "model.diffusion_model.output_blocks.8.0.weight",
        "te1": "conditioner.embedders.0.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight",
        "te2": "conditioner.embedders.1.model.token_embedding.weight",
    }
    a = _ckpt(tmp_path / "a.safetensors", {k: 0.0 for k in keys.values()})
    b = _ckpt(tmp_path / "b.safetensors", {k: 1.0 for k in keys.values()})
    out = tmp_path / "merged_ckpt.safetensors"
    run_worker_sync({
        "operation": "checkpoint_merge",
        "method": "weighted_sum",
        "model_a": str(a),
        "donors": [{"path": str(b), "weight": 1.0}],
        "output_path": str(out),
        "alpha": 0.5,
        "slider_mode": "blocks",
        "block_weights": {"BASE": 0.9, "IN00": 0.2, "OUT08": 0.7},
        "text_encoder_weight": 0.1,
        "precision": "fp32",
    })
    t, _ = read_f32_tensors(out)
    assert t[keys["te1"]][0] == pytest.approx(0.9, abs=1e-5)
    assert t[keys["te2"]][0] == pytest.approx(0.9, abs=1e-5)
    assert t[keys["time"]][0] == pytest.approx(0.2, abs=1e-5)
    assert t[keys["label"]][0] == pytest.approx(0.2, abs=1e-5)
    assert t[keys["in00"]][0] == pytest.approx(0.2, abs=1e-5)
    assert t[keys["out"]][0] == pytest.approx(0.7, abs=1e-5)
    assert t[keys["out08"]][0] == pytest.approx(0.7, abs=1e-5)

    # Global mode keeps the dedicated Text Encoders slider in charge
    out_g = tmp_path / "merged_global.safetensors"
    run_worker_sync({
        "operation": "checkpoint_merge",
        "method": "weighted_sum",
        "model_a": str(a),
        "donors": [{"path": str(b), "weight": 1.0}],
        "output_path": str(out_g),
        "alpha": 0.5,
        "slider_mode": "global",
        "text_encoder_weight": 0.3,
        "precision": "fp32",
    })
    tg, _ = read_f32_tensors(out_g)
    assert tg[keys["te1"]][0] == pytest.approx(0.3, abs=1e-5)
    assert tg[keys["time"]][0] == pytest.approx(0.5, abs=1e-5)


# ---------------------------------------------------------------------------
# 2. Mismatched-rank LoRA + LoRA (linear and conv2d), plus same-rank and 3-way
# ---------------------------------------------------------------------------

P = "lora_unet_input_blocks_1_0"


def _lin(rng: random.Random, r: int, out: int, inn: int, alpha: float | None = None, prefix: str = P) -> tuple[dict, list]:
    down = _rand(rng, (r, inn))
    up = _rand(rng, (out, r))
    t: dict = {f"{prefix}.lora_down.weight": down, f"{prefix}.lora_up.weight": up}
    scale = 1.0
    if alpha is not None:
        t[f"{prefix}.alpha"] = [alpha]
        scale = alpha / r
    delta = [[scale * v for v in row] for row in _matmul(up, down)]
    return t, delta


def _conv(rng: random.Random, r: int, o: int, i: int, k: int, alpha: float | None = None, prefix: str = P) -> tuple[dict, list]:
    down = _rand(rng, (r, i, k, k))
    up = [[[[v]] for v in row] for row in _rand(rng, (o, r))]
    t: dict = {f"{prefix}.lora_down.weight": down, f"{prefix}.lora_up.weight": up}
    scale = 1.0
    if alpha is not None:
        t[f"{prefix}.alpha"] = [alpha]
        scale = alpha / r
    dn2 = [[down[rr][ii][y][x] for ii in range(i) for y in range(k) for x in range(k)] for rr in range(r)]
    up2 = [[up[oo][rr][0][0] for rr in range(r)] for oo in range(o)]
    delta = _reshape([scale * v for v in _flat(_matmul(up2, dn2))], [o, i, k, k])
    return t, delta


def test_lora_merge_mismatched_ranks_linear(tmp_path: Path) -> None:
    rng = random.Random(1)
    a, da = _lin(rng, 8, 16, 12, alpha=4.0)
    b, db = _lin(rng, 16, 16, 12, alpha=16.0)
    out, res = _merge(tmp_path, a, b, 0.7, 0.3)
    assert res["merged_modules"] == 1
    expected = [
        [0.7 * x + 0.3 * y for x, y in zip(ra, rb)] for ra, rb in zip(da, db)
    ]
    got = _module_delta(out, P)
    assert _max_abs_diff(got, expected) < 1e-4
    # Not just LoRA A: B genuinely contributes
    assert _max_abs_diff(got, [[0.7 * x for x in row] for row in da]) > 1e-3
    hdr = _header(out)
    assert "__metadata__" in hdr and "plinth_merge_recipe" in hdr["__metadata__"]


def test_lora_merge_mismatched_ranks_conv2d(tmp_path: Path) -> None:
    rng = random.Random(2)
    a, da = _conv(rng, 4, 6, 5, 3, alpha=2.0)
    b, db = _conv(rng, 8, 6, 5, 3)
    out, _ = _merge(tmp_path, a, b, 0.6, 0.4)
    expected = _add_scaled(da, da, 0.6, db, 0.4)
    assert _max_abs_diff(_module_delta(out, P), expected) < 1e-4
    hdr = _header(out)
    assert len(hdr[f"{P}.lora_down.weight"]["shape"]) == 4
    assert hdr[f"{P}.lora_up.weight"]["shape"][2:] == [1, 1]


def test_lora_merge_same_rank_is_exact_weighted_sum(tmp_path: Path) -> None:
    rng = random.Random(3)
    a, da = _lin(rng, 4, 10, 10, alpha=2.0)
    b, db = _lin(rng, 4, 10, 10, alpha=8.0)
    out, _ = _merge(tmp_path, a, b, 0.5, -0.25)
    expected = [[0.5 * x - 0.25 * y for x, y in zip(ra, rb)] for ra, rb in zip(da, db)]
    assert _max_abs_diff(_module_delta(out, P), expected) < 1e-4


def test_lora_merge_three_loras_mixed_ranks(tmp_path: Path) -> None:
    rng = random.Random(4)
    a, da = _lin(rng, 2, 8, 8)
    b, db = _lin(rng, 4, 8, 8)
    c, dc = _lin(rng, 6, 8, 8, alpha=3.0)
    pc = _write(tmp_path / "c.safetensors", c)
    out, _ = _merge(tmp_path, a, b, 0.5, 0.25, extra_loras=[{"path": str(pc), "weight": 0.75}])
    expected = [
        [0.5 * x + 0.25 * y + 0.75 * z for x, y, z in zip(ra, rb, rc)]
        for ra, rb, rc in zip(da, db, dc)
    ]
    assert _max_abs_diff(_module_delta(out, P), expected) < 1e-4


def test_lora_merge_single_side_module_scaled(tmp_path: Path) -> None:
    rng = random.Random(5)
    a, da = _lin(rng, 4, 8, 8, alpha=4.0)
    b, _ = _lin(rng, 4, 8, 8, prefix="lora_unet_other")
    out, res = _merge(tmp_path, a, b, 0.5, 1.0)
    assert res["single_side_modules"] == 2
    assert _max_abs_diff(_module_delta(out, P), [[0.5 * v for v in row] for row in da]) < 1e-5


# ---------------------------------------------------------------------------
# 3. Tucker lora_mid conv
# ---------------------------------------------------------------------------


def _tucker(rng: random.Random, ri: int, ro: int, o: int, i: int, k: int, prefix: str = P) -> tuple[dict, list]:
    down = [[[[v]] for v in row] for row in _rand(rng, (ri, i))]
    mid = _rand(rng, (ro, ri, k, k))
    up = [[[[v]] for v in row] for row in _rand(rng, (o, ro))]
    t = {
        f"{prefix}.lora_down.weight": down,
        f"{prefix}.lora_mid.weight": mid,
        f"{prefix}.lora_up.weight": up,
        f"{prefix}.alpha": [float(ri)],
    }
    delta = [[[[0.0] * k for _ in range(k)] for _ in range(i)] for _ in range(o)]
    for oo in range(o):
        for ii in range(i):
            for y in range(k):
                for x in range(k):
                    delta[oo][ii][y][x] = sum(
                        up[oo][a][0][0] * mid[a][b][y][x] * down[b][ii][0][0]
                        for a in range(ro) for b in range(ri)
                    )
    return t, delta


def test_lora_merge_tucker_lora_mid(tmp_path: Path) -> None:
    rng = random.Random(6)
    a, da = _tucker(rng, 3, 2, 6, 5, 3)
    b, db = _conv(rng, 8, 6, 5, 3, alpha=4.0)
    out, res = _merge(tmp_path, a, b, 0.6, 0.4)
    assert res["warnings"] == []
    assert _max_abs_diff(_module_delta(out, P), _add_scaled(da, da, 0.6, db, 0.4)) < 1e-4

    # Tucker + Tucker
    c, dc = _tucker(rng, 2, 3, 6, 5, 3)
    out2, _ = _merge(tmp_path, a, c, 1.0, 0.5, name="tt")
    assert _max_abs_diff(_module_delta(out2, P), _add_scaled(da, da, 1.0, dc, 0.5)) < 1e-4


def test_lora_merge_single_side_tucker_preserved(tmp_path: Path) -> None:
    rng = random.Random(7)
    a, da = _tucker(rng, 3, 2, 6, 5, 3)
    b, _ = _lin(rng, 2, 4, 4, prefix="lora_unet_other")
    out, _ = _merge(tmp_path, a, b, 0.5, 1.0)
    hdr = _header(out)
    assert f"{P}.lora_mid.weight" in hdr
    assert _max_abs_diff(_module_delta(out, P), _add_scaled(da, da, 0.5, da, 0.0)) < 1e-5


# ---------------------------------------------------------------------------
# 4. DoRA dora_scale
# ---------------------------------------------------------------------------


def test_lora_merge_dora_scale_blended_and_preserved(tmp_path: Path) -> None:
    rng = random.Random(8)
    a, da = _lin(rng, 4, 6, 6)
    b, db = _lin(rng, 8, 6, 6)
    sa = [[v] for v in _rand(rng, (6,))]
    sb = [[v] for v in _rand(rng, (6,))]
    a[f"{P}.dora_scale"] = sa
    b[f"{P}.dora_scale"] = sb
    out, res = _merge(tmp_path, a, b, 0.75, 0.25)
    t = _read(out)
    assert _max_abs_diff(t[f"{P}.dora_scale"], [[0.75 * x[0] + 0.25 * y[0]] for x, y in zip(sa, sb)]) < 1e-5
    assert _max_abs_diff(_module_delta(out, P), _add_scaled(da, da, 0.75, db, 0.25)) < 1e-4

    # Only A is DoRA -> keep A's dora_scale, with a warning
    b2 = {k: v for k, v in b.items() if not k.endswith(".dora_scale")}
    out2, res2 = _merge(tmp_path, a, b2, 0.5, 0.5, name="d2")
    assert _max_abs_diff(_read(out2)[f"{P}.dora_scale"], sa) < 1e-6
    assert any("dora_scale" in w for w in res2["warnings"])

    # Single-side DoRA module keeps its dora_scale
    b3, _ = _lin(rng, 2, 4, 4, prefix="lora_unet_other")
    out3, _ = _merge(tmp_path, a, b3, 0.5, 1.0, name="d3")
    assert _max_abs_diff(_read(out3)[f"{P}.dora_scale"], sa) < 1e-6


# ---------------------------------------------------------------------------
# 5. LoKr
# ---------------------------------------------------------------------------


def test_lora_merge_lokr_with_lokr_and_lora(tmp_path: Path) -> None:
    rng = random.Random(9)
    w1 = _rand(rng, (2, 3))
    w2 = _rand(rng, (4, 2))
    a = {f"{P}.lokr_w1": w1, f"{P}.lokr_w2": w2}
    da = _kron(w1, w2)

    w1b = _rand(rng, (2, 2))
    w2a = _rand(rng, (4, 2))
    w2b = _rand(rng, (2, 3))
    b = {f"{P}.lokr_w1": w1b, f"{P}.lokr_w2_a": w2a, f"{P}.lokr_w2_b": w2b}
    db = _kron(w1b, _matmul(w2a, w2b))
    assert _shape(da) == _shape(db) == (8, 6)

    out, res = _merge(tmp_path, a, b, 0.6, 0.4)
    assert res["warnings"] == []
    assert _max_abs_diff(_module_delta(out, P), _add_scaled(da, da, 0.6, db, 0.4)) < 1e-4

    # LoKr + standard LoRA
    c, dc = _lin(rng, 3, 8, 6)
    out2, _ = _merge(tmp_path, a, c, 0.5, 0.5, name="ll")
    assert _max_abs_diff(_module_delta(out2, P), _add_scaled(da, da, 0.5, dc, 0.5)) < 1e-4


def test_lora_merge_single_side_lokr_preserved(tmp_path: Path) -> None:
    rng = random.Random(10)
    w1 = _rand(rng, (2, 3))
    w2a = _rand(rng, (4, 2))
    w2b = _rand(rng, (2, 3))
    a = {f"{P}.lokr_w1": w1, f"{P}.lokr_w2_a": w2a, f"{P}.lokr_w2_b": w2b, f"{P}.alpha": [2.0]}
    b, _ = _lin(rng, 2, 4, 4, prefix="lora_unet_other")
    out, _ = _merge(tmp_path, a, b, 0.5, 1.0)
    hdr = _header(out)
    for suffix in ("lokr_w1", "lokr_w2_a", "lokr_w2_b", "alpha"):
        assert f"{P}.{suffix}" in hdr, suffix
    da = _kron(w1, _matmul(w2a, w2b))
    expected = [[0.5 * (2.0 / 2) * v for v in row] for row in da]
    assert _max_abs_diff(_module_delta(out, P), expected) < 1e-5


def test_lokr_conv_tucker_reconstruction() -> None:
    """LoKr conv with Tucker t2 reconstructs to a 4-D delta (worker-side, needs numpy)."""
    np = pytest.importorskip("numpy")
    from app.services import merge_worker as mw

    rng = np.random.default_rng(0)
    w1 = rng.normal(size=(2, 2)).astype(np.float32)
    t2 = rng.normal(size=(2, 2, 3, 3)).astype(np.float32)
    w2a = rng.normal(size=(2, 3)).astype(np.float32)
    w2b = rng.normal(size=(2, 2)).astype(np.float32)
    w2 = np.einsum("ijhw,ip,jr->prhw", t2, w2a, w2b)
    got = mw._kron_any(w1, w2)
    assert got.shape == (6, 4, 3, 3)
    ref = _kron_conv(w1.tolist(), w2.tolist())
    assert np.max(np.abs(got - np.array(ref, dtype=np.float32))) < 1e-5


# ---------------------------------------------------------------------------
# 6. Warnings on exotic / incompatible tensors
# ---------------------------------------------------------------------------


def test_lora_merge_warns_on_exotic_tensor(tmp_path: Path) -> None:
    rng = random.Random(11)
    a, da = _lin(rng, 4, 6, 6)
    b, db = _lin(rng, 4, 6, 6)
    b[f"{P}.hada_w1_a"] = _rand(rng, (2, 2))
    out, res = _merge(tmp_path, a, b, 0.5, 0.5)
    assert any("hada_w1_a" in w for w in res["warnings"])
    assert f"{P}.hada_w1_a" in _header(out)  # preserved, not silently dropped
    assert _max_abs_diff(_module_delta(out, P), _add_scaled(da, da, 0.5, db, 0.5)) < 1e-4


def test_lora_merge_warns_on_incompatible_shapes(tmp_path: Path) -> None:
    rng = random.Random(12)
    a, da = _lin(rng, 4, 6, 6)
    b, _ = _lin(rng, 4, 6, 5)  # different input dim -> incompatible
    out, res = _merge(tmp_path, a, b, 0.5, 0.5)
    assert any("incompatible" in w for w in res["warnings"])
    assert _max_abs_diff(_module_delta(out, P), [[0.5 * v for v in row] for row in da]) < 1e-4
