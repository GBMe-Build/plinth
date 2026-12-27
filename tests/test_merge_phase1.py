"""Comprehensive Phase 1 tests for Plinth Native Merge & LoRA Tools + VAE/TE multi-select."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app, normalize_txt2img_overrides
from app.services.merge_catalog import (
    EASY_GROUPS,
    MERGE_METHODS,
    SDXL_BLOCK_IDS,
    classify_sdxl_key,
    expand_easy_to_blocks,
    resolve_block_weights,
)
from app.services.merge_jobs import find_merge_python, run_worker_sync
from app.services.safetensors_io import (
    clear_safetensors_metadata,
    detect_module_role,
    inspect_safetensors,
    remap_override_keys,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "app" / "static"


# ---------------------------------------------------------------------------
# Pure-Python Synthetic Safetensors Builder (no torch/numpy needed in test venv)
# ---------------------------------------------------------------------------

def write_synthetic_safetensors(
    path: Path,
    tensors: dict[str, tuple[list[int], list[float], str]],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a valid little-endian .safetensors file using struct + json.

    tensors: {key: (shape, flat_float_values, dtype_str)} where dtype_str is "F32" or "F16".
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for key, (shape, vals, dtype) in tensors.items():
        if dtype == "F32":
            raw = struct.pack(f"<{len(vals)}f", *vals)
        elif dtype == "F16":
            raw = struct.pack(f"<{len(vals)}e", *vals)
        else:
            raise ValueError(f"Unsupported test dtype: {dtype}")
        header[key] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for ch in chunks:
            f.write(ch)
    return path


def read_f32_tensors(path: Path) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Read back float tensors from a .safetensors file in pure Python."""
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
        data_offset = 8 + hlen
        out: dict[str, list[float]] = {}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            f.seek(data_offset + start)
            raw = f.read(end - start)
            dt = meta["dtype"]
            if dt == "F32":
                n = len(raw) // 4
                out[k] = list(struct.unpack(f"<{n}f", raw))
            elif dt == "F16":
                n = len(raw) // 2
                out[k] = list(struct.unpack(f"<{n}e", raw))
            elif dt == "BF16":
                n = len(raw) // 2
                u16s = struct.unpack(f"<{n}H", raw)
                out[k] = [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]
        return out, header


def _make_sdxl_ckpt(path: Path, fill_in: float, fill_out: float, fill_te: float, fill_vae: float = 0.5, extra_key: bool = False) -> Path:
    tensors: dict[str, tuple[list[int], list[float], str]] = {
        "model.diffusion_model.label_emb.0.0.weight": ([4, 4], [fill_in] * 16, "F32"),
        "model.diffusion_model.input_blocks.0.0.weight": ([4, 4], [fill_in] * 16, "F32"),
        "model.diffusion_model.middle_block.0.weight": ([4, 4], [fill_in] * 16, "F32"),
        "model.diffusion_model.output_blocks.8.0.weight": ([4, 4], [fill_out] * 16, "F32"),
        "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight": ([4, 768], [fill_te] * (4 * 768), "F32"),
        "conditioner.embedders.1.model.token_embedding.weight": ([4, 1280], [fill_te] * (4 * 1280), "F32"),
        "first_stage_model.encoder.conv_in.weight": ([2, 2], [fill_vae] * 4, "F32"),
    }
    if extra_key:
        tensors["model.diffusion_model.input_blocks.1.extra.weight"] = ([4, 4], [7.25] * 16, "F32")
    return write_synthetic_safetensors(
        path,
        tensors,
        metadata={"modelspec.title": path.stem, "ss_tag_frequency": json.dumps({"1_char": {"ohwx woman": 42, "portrait": 18}})},
    )


def _make_sd15_ckpt(path: Path, fill: float) -> Path:
    tensors: dict[str, tuple[list[int], list[float], str]] = {
        "model.diffusion_model.input_blocks.0.0.weight": ([4, 4], [fill] * 16, "F32"),
        "model.diffusion_model.output_blocks.2.0.weight": ([4, 4], [fill] * 16, "F32"),
        "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight": ([4, 768], [fill] * (4 * 768), "F32"),
        "first_stage_model.encoder.conv_in.weight": ([2, 2], [0.25] * 4, "F32"),
    }
    return write_synthetic_safetensors(path, tensors, metadata={"modelspec.title": path.stem})


def _wait_job(client: TestClient, job_id: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        job = res.json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.08)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


# ---------------------------------------------------------------------------
# 1. JS Syntax & Catalog Checks
# ---------------------------------------------------------------------------

def test_merge_js_syntax_valid() -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    for fname in ("app.js", "merge.js"):
        proc = subprocess.run([node, "--check", str(STATIC_DIR / fname)], capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed on {fname}: {proc.stderr}"


def test_catalog_11_methods_20_blocks_and_classifier() -> None:
    assert len(MERGE_METHODS) == 11
    ids = {m["id"] for m in MERGE_METHODS}
    assert ids == {
        "weighted_sum", "slerp", "add_difference", "train_difference",
        "ties", "dare", "task_arithmetic", "breadcrumbs", "della",
        "nuslerp", "model_stock",
    }
    for m in MERGE_METHODS:
        assert m["tagline"] and m["plain_english"] and m["when_to_use"]

    assert len(SDXL_BLOCK_IDS) == 20
    assert SDXL_BLOCK_IDS[0] == "BASE"
    assert "MID" in SDXL_BLOCK_IDS
    assert len(EASY_GROUPS) == 5

    # Easy expansion covers all 20 blocks
    expanded = expand_easy_to_blocks({"composition": 0.1, "anatomy": 0.2, "faces": 0.9, "style": 0.5, "lighting": 0.8})
    assert expanded["BASE"] == pytest.approx(0.1)
    assert expanded["IN04"] == pytest.approx(0.2)
    assert expanded["MID"] == pytest.approx(0.9)
    assert expanded["OUT03"] == pytest.approx(0.5)
    assert expanded["OUT08"] == pytest.approx(0.8)

    # SD 1.5 forces global alpha
    bw, te = resolve_block_weights("easy", 0.35, {"faces": 0.9}, None, 0.7, is_sd15=True)
    assert all(v == pytest.approx(0.35) for v in bw.values())
    assert te == pytest.approx(0.7)

    # Key classifier (checkpoint & Kohya/PEFT LoRA)
    assert classify_sdxl_key("model.diffusion_model.input_blocks.4.0.weight") == "IN04"
    assert classify_sdxl_key("model.diffusion_model.middle_block.1.weight") == "MID"
    assert classify_sdxl_key("model.diffusion_model.output_blocks.7.0.weight") == "OUT07"
    assert classify_sdxl_key("model.diffusion_model.time_embed.0.weight") == "IN00"  # SuperMerger / Neo Merger: TIME -> IN00
    assert classify_sdxl_key("conditioner.embedders.0.transformer.text_model.x") == "BASE"  # SuperMerger / Neo Merger: CLIP-L -> BASE
    assert classify_sdxl_key("first_stage_model.encoder.conv_in.weight") == "VAE"
    assert classify_sdxl_key("lora_te2_text_model_encoder_layers_0") == "BASE"  # CLIP-G -> BASE
    assert classify_sdxl_key("lora_unet_mid_block_attentions_0") == "MID"


# ---------------------------------------------------------------------------
# 2. Header-Only Inspector, Role Detection (768 vs 1280), Remapping & Clear Metadata
# ---------------------------------------------------------------------------

def test_inspect_roles_remapping_and_clear_metadata(tmp_path: Path) -> None:
    sdxl = _make_sdxl_ckpt(tmp_path / "sdxl.safetensors", 1.0, 2.0, 0.5)
    sd15 = _make_sd15_ckpt(tmp_path / "sd15.safetensors", 1.0)
    vae = write_synthetic_safetensors(
        tmp_path / "my_vae.safetensors",
        {"encoder.conv_in.weight": ([2, 2], [9.0] * 4, "F32")},
    )
    te1 = write_synthetic_safetensors(
        tmp_path / "clip_l.safetensors",
        {"text_model.embeddings.token_embedding.weight": ([4, 768], [3.0] * (4 * 768), "F32")},
    )
    te2 = write_synthetic_safetensors(
        tmp_path / "clip_g.safetensors",
        {"text_model.embeddings.token_embedding.weight": ([4, 1280], [4.0] * (4 * 1280), "F32")},
    )

    insp_sdxl = inspect_safetensors(sdxl)
    assert insp_sdxl["architecture"] == "sdxl"
    assert insp_sdxl["supports_block_sliders"] is True
    assert insp_sdxl["trigger_words"][0]["tag"] == "ohwx woman"

    insp_sd15 = inspect_safetensors(sd15)
    assert insp_sd15["architecture"] == "sd15"
    assert insp_sd15["supports_block_sliders"] is False

    assert detect_module_role(vae)["role"] == "vae"
    assert detect_module_role(te1)["role"] == "te1"
    assert detect_module_role(te1)["hidden_size"] == 768
    assert detect_module_role(te2)["role"] == "te2"
    assert detect_module_role(te2)["hidden_size"] == 1280

    # Verify remapping into SDXL checkpoint (including HF TE2 -> OpenCLIP TE2!)
    _, ckpt_hdr = read_f32_tensors(sdxl)
    _, te2_hdr = read_f32_tensors(te2)
    remap = remap_override_keys(te2_hdr, "te2", ckpt_hdr, checkpoint_arch="sdxl")
    assert "conditioner.embedders.1.model.token_embedding.weight" in remap["replaced_keys"]
    assert not remap["shape_mismatches"]

    # Clear metadata creates a clean copy without modifying source
    clean_out = tmp_path / "sdxl_clean.safetensors"
    res = clear_safetensors_metadata(sdxl, clean_out)
    assert res["removed_metadata_keys"] >= 2
    assert inspect_safetensors(clean_out)["metadata_key_count"] == 0
    assert inspect_safetensors(sdxl)["metadata_key_count"] >= 2


# ---------------------------------------------------------------------------
# 3. Real Tensor Math Tests via Merge Worker (All 11 Methods + Block Sliders)
# ---------------------------------------------------------------------------

def test_all_11_merge_methods_and_block_sliders(tmp_path: Path) -> None:
    # Ensure a numpy Python is detected
    py = find_merge_python()
    assert Path(py).is_file()

    a_path = _make_sdxl_ckpt(tmp_path / "A.safetensors", fill_in=1.0, fill_out=1.0, fill_te=1.0, extra_key=True)
    b_path = _make_sdxl_ckpt(tmp_path / "B.safetensors", fill_in=3.0, fill_out=5.0, fill_te=9.0)
    c_path = _make_sdxl_ckpt(tmp_path / "C.safetensors", fill_in=2.0, fill_out=2.0, fill_te=2.0)

    # Weighted Sum with per-block weights: IN00=0.0 (stays A=1.0), OUT08=1.0 (becomes B=5.0), TE=0.5 (avg=5.0)
    out_ws = tmp_path / "out_ws.safetensors"
    res = run_worker_sync({
        "operation": "checkpoint_merge",
        "method": "weighted_sum",
        "model_a": str(a_path),
        "donors": [{"path": str(b_path), "weight": 1.0}],
        "output_path": str(out_ws),
        "alpha": 0.5,
        "slider_mode": "blocks",
        "block_weights": {"IN00": 0.0, "OUT08": 1.0},
        "text_encoder_weight": 0.5,
        "precision": "fp32",
    })
    assert res["unmatched_tensors"] == 1  # extra_key kept from Model A
    t, _ = read_f32_tensors(out_ws)
    assert t["model.diffusion_model.input_blocks.0.0.weight"][0] == pytest.approx(1.0, abs=1e-4)
    assert t["model.diffusion_model.output_blocks.8.0.weight"][0] == pytest.approx(5.0, abs=1e-4)
    assert t["conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight"][0] == pytest.approx(5.0, abs=1e-4)
    assert t["model.diffusion_model.input_blocks.1.extra.weight"][0] == pytest.approx(7.25, abs=1e-4)

    # Add Difference: A + 0.5 * (B - C) -> IN00 = 1 + 0.5*(3-2) = 1.5
    out_ad = tmp_path / "out_ad.safetensors"
    run_worker_sync({
        "operation": "checkpoint_merge",
        "method": "add_difference",
        "model_a": str(a_path),
        "donors": [{"path": str(b_path), "weight": 1.0}],
        "model_c": str(c_path),
        "output_path": str(out_ad),
        "alpha": 0.5,
        "slider_mode": "global",
        "precision": "fp32",
    })
    t_ad, _ = read_f32_tensors(out_ad)
    assert t_ad["model.diffusion_model.input_blocks.0.0.weight"][0] == pytest.approx(1.5, abs=1e-4)

    # Smoke-test every remaining method (SLERP, Train Difference, TIES, DARE, Task Arithmetic, Breadcrumbs, DELLA, NuSLERP rowwise, Model Stock + norm_clamp)
    for method in ("slerp", "train_difference", "ties", "dare", "task_arithmetic", "breadcrumbs", "della", "nuslerp", "model_stock"):
        out_m = tmp_path / f"out_{method}.safetensors"
        donors = [{"path": str(b_path), "weight": 1.0}]
        if method in ("ties", "dare", "task_arithmetic", "breadcrumbs", "della", "nuslerp", "model_stock"):
            donors.append({"path": str(c_path), "weight": 0.5})
        r = run_worker_sync({
            "operation": "checkpoint_merge",
            "method": method,
            "model_a": str(a_path),
            "donors": donors,
            "model_c": str(c_path) if method == "train_difference" else None,
            "output_path": str(out_m),
            "alpha": 0.5,
            "slider_mode": "global",
            "density": 0.7,
            "epsilon": 0.1,
            "gamma": 0.05,
            "nuslerp_rowwise": method == "nuslerp",
            "norm_clamp": method == "task_arithmetic",
            "precision": "fp16",
        })
        assert out_m.is_file()
        assert r["merged_tensors"] >= 6


# ---------------------------------------------------------------------------
# 4. LoRA Bake-in (Kohya, DoRA, LoKr), LoRA Merge & SVD LoRA Extract
# ---------------------------------------------------------------------------

def test_lora_bake_dora_lokr_merge_and_extract(tmp_path: Path) -> None:
    ckpt = _make_sdxl_ckpt(tmp_path / "base.safetensors", fill_in=2.0, fill_out=2.0, fill_te=1.0)

    # 4a. Standard Kohya LoRA (rank 2, alpha 2 -> scale=1.0, up=ones(4,2), down=ones(2,4) -> delta=2.0 everywhere)
    lora_a = write_synthetic_safetensors(
        tmp_path / "lora_a.safetensors",
        {
            "lora_unet_input_blocks_0_0.lora_down.weight": ([2, 4], [1.0] * 8, "F32"),
            "lora_unet_input_blocks_0_0.lora_up.weight": ([4, 2], [1.0] * 8, "F32"),
            "lora_unet_input_blocks_0_0.alpha": ([], [2.0], "F32"),
        },
    )
    # Dry run first
    dry = run_worker_sync({
        "operation": "lora_bake",
        "checkpoint_path": str(ckpt),
        "lora_path": str(lora_a),
        "dry_run": True,
    })
    assert dry["matched_modules"] == 1
    assert dry["unmatched_modules"] == 0

    # Real bake at strength 0.5 -> 2.0 + 0.5 * 2.0 = 3.0
    baked = tmp_path / "baked.safetensors"
    run_worker_sync({
        "operation": "lora_bake",
        "checkpoint_path": str(ckpt),
        "lora_path": str(lora_a),
        "output_path": str(baked),
        "strength": 0.5,
        "slider_mode": "global",
        "precision": "fp32",
    })
    tb, _ = read_f32_tensors(baked)
    assert tb["model.diffusion_model.input_blocks.0.0.weight"][0] == pytest.approx(3.0, abs=1e-4)

    # 4b. DoRA bake-in (re-normalizes each row to dora_scale)
    dora = write_synthetic_safetensors(
        tmp_path / "dora.safetensors",
        {
            "lora_unet_input_blocks_0_0.lora_down.weight": ([2, 4], [0.5] * 8, "F32"),
            "lora_unet_input_blocks_0_0.lora_up.weight": ([4, 2], [0.5] * 8, "F32"),
            "lora_unet_input_blocks_0_0.alpha": ([], [2.0], "F32"),
            "lora_unet_input_blocks_0_0.dora_scale": ([4], [4.0, 4.0, 4.0, 4.0], "F32"),
        },
    )
    baked_dora = tmp_path / "baked_dora.safetensors"
    run_worker_sync({
        "operation": "lora_bake",
        "checkpoint_path": str(ckpt),
        "lora_path": str(dora),
        "output_path": str(baked_dora),
        "strength": 1.0,
        "slider_mode": "global",
        "precision": "fp32",
    })
    td, _ = read_f32_tensors(baked_dora)
    row0 = td["model.diffusion_model.input_blocks.0.0.weight"][:4]
    row0_norm = sum(x * x for x in row0) ** 0.5
    assert row0_norm == pytest.approx(4.0, abs=1e-3)

    # 4c. LoKr bake-in (kron(2x2 ones, 2x2 ones) = 4x4 ones -> 2.0 + 1.0 = 3.0)
    lokr = write_synthetic_safetensors(
        tmp_path / "lokr.safetensors",
        {
            "lora_unet_input_blocks_0_0.lokr_w1": ([2, 2], [1.0] * 4, "F32"),
            "lora_unet_input_blocks_0_0.lokr_w2": ([2, 2], [1.0] * 4, "F32"),
        },
    )
    baked_lokr = tmp_path / "baked_lokr.safetensors"
    run_worker_sync({
        "operation": "lora_bake",
        "checkpoint_path": str(ckpt),
        "lora_path": str(lokr),
        "output_path": str(baked_lokr),
        "strength": 1.0,
        "slider_mode": "global",
        "precision": "fp32",
    })
    tlk, _ = read_f32_tensors(baked_lokr)
    assert tlk["model.diffusion_model.input_blocks.0.0.weight"][0] == pytest.approx(3.0, abs=1e-4)

    # 4d. LoRA Merge (exact rank concatenation: 0.5*lora_a + 1.0*lora_b)
    lora_b = write_synthetic_safetensors(
        tmp_path / "lora_b.safetensors",
        {
            "lora_unet_input_blocks_0_0.lora_down.weight": ([2, 4], [2.0] * 8, "F32"),
            "lora_unet_input_blocks_0_0.lora_up.weight": ([4, 2], [1.0] * 8, "F32"),
            "lora_unet_input_blocks_0_0.alpha": ([], [2.0], "F32"),
        },
    )
    merged_lora = tmp_path / "merged_lora.safetensors"
    rm = run_worker_sync({
        "operation": "lora_merge",
        "lora_a": str(lora_a),
        "lora_b": str(lora_b),
        "weight_a": 0.5,
        "weight_b": 1.0,
        "output_path": str(merged_lora),
        "precision": "fp32",
    })
    assert rm["merged_modules"] == 1
    # Bake merged_lora into ckpt at 1.0: delta = 0.5*2.0 + 1.0*4.0 = 5.0 -> 2.0 + 5.0 = 7.0
    baked_merged = tmp_path / "baked_merged.safetensors"
    run_worker_sync({
        "operation": "lora_bake",
        "checkpoint_path": str(ckpt),
        "lora_path": str(merged_lora),
        "output_path": str(baked_merged),
        "strength": 1.0,
        "slider_mode": "global",
        "precision": "fp32",
    })
    tbm, _ = read_f32_tensors(baked_merged)
    assert tbm["model.diffusion_model.input_blocks.0.0.weight"][0] == pytest.approx(7.0, abs=1e-3)

    # 4e. SVD LoRA Extract (finetuned - base) then bake back into base -> reconstructs finetuned!
    ft_ckpt = _make_sdxl_ckpt(tmp_path / "finetuned.safetensors", fill_in=3.5, fill_out=2.0, fill_te=1.0)
    extracted = tmp_path / "extracted.safetensors"
    rext = run_worker_sync({
        "operation": "lora_extract",
        "finetuned_path": str(ft_ckpt),
        "base_path": str(ckpt),
        "output_path": str(extracted),
        "rank": 4,
        "conv_rank": 4,
        "clamp": 1.0,
        "include_text_encoders": False,
        "precision": "fp32",
    })
    assert rext["extracted_modules"] >= 1
    rebuilt = tmp_path / "rebuilt.safetensors"
    run_worker_sync({
        "operation": "lora_bake",
        "checkpoint_path": str(ckpt),
        "lora_path": str(extracted),
        "output_path": str(rebuilt),
        "strength": 1.0,
        "slider_mode": "global",
        "precision": "fp32",
    })
    tr, _ = read_f32_tensors(rebuilt)
    assert tr["model.diffusion_model.input_blocks.0.0.weight"][0] == pytest.approx(3.5, abs=1e-3)


# ---------------------------------------------------------------------------
# 5. FastAPI End-to-End API Tests (Merge, Save Active Model, Presets, VAE/TE Multi-Select)
# ---------------------------------------------------------------------------

def test_merge_api_end_to_end_and_save_active(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))

    ckpt_dir = tmp_path / "models" / "checkpoints"
    vae_dir = tmp_path / "models" / "vae"
    te_dir = tmp_path / "models" / "text_encoder"

    a = _make_sdxl_ckpt(ckpt_dir / "ModelA.safetensors", 1.0, 1.0, 1.0)
    b = _make_sdxl_ckpt(ckpt_dir / "ModelB.safetensors", 3.0, 3.0, 3.0)
    sd15_a = _make_sd15_ckpt(ckpt_dir / "SD15_A.safetensors", 1.0)
    sd15_b = _make_sd15_ckpt(ckpt_dir / "SD15_B.safetensors", 3.0)
    vae = write_synthetic_safetensors(vae_dir / "sdxl_vae.safetensors", {"encoder.conv_in.weight": ([2, 2], [8.5] * 4, "F32")})
    te1 = write_synthetic_safetensors(te_dir / "clip_l.safetensors", {"text_model.embeddings.token_embedding.weight": ([4, 768], [6.5] * (4 * 768), "F32")})
    te2 = write_synthetic_safetensors(te_dir / "clip_g.safetensors", {"text_model.embeddings.token_embedding.weight": ([4, 1280], [7.5] * (4 * 1280), "F32")})

    # Catalog & models
    assert len(client.get("/api/merge/methods").json()["methods"]) == 11
    assert len(client.get("/api/merge/blocks").json()["blocks"]) == 20
    models = client.get("/api/merge/models").json()
    assert len(models["checkpoints"]) == 4
    assert len(models["vaes"]) == 1
    assert len(models["text_encoders"]) == 2

    # Forge modules endpoint lists VAE + CLIP-L + CLIP-G with auto-detected roles
    mods = client.get("/api/forge/modules").json()["modules"]
    roles = {m["filename"]: m["role"] for m in mods}
    assert roles["sdxl_vae.safetensors"] == "vae"
    assert roles["clip_l.safetensors"] == "te1"
    assert roles["clip_g.safetensors"] == "te2"

    # Path traversal rejected
    bad = client.post("/api/merge/inspect", json={"path": "/etc/passwd"})
    assert bad.status_code == 400

    # SD 1.5 preflight warns about block sliders & succeeds
    pf = client.post("/api/merge/preflight", json={
        "method": "weighted_sum",
        "model_a": str(sd15_a),
        "model_b": str(sd15_b),
        "slider_mode": "easy",
    })
    assert pf.status_code == 200
    assert pf.json()["architecture"] == "sd15"
    assert pf.json()["supports_block_sliders"] is False
    assert any("SD 1.5" in w for w in pf.json()["warnings"])

    # Real background Checkpoint Merge job
    start_res = client.post("/api/merge/run", json={
        "method": "weighted_sum",
        "model_a": str(a),
        "model_b": str(b),
        "alpha": 0.5,
        "slider_mode": "global",
        "output_name": "Merged_AB",
        "precision": "fp32",
    })
    assert start_res.status_code == 200
    job = _wait_job(client, start_res.json()["job_id"])
    assert job["status"] == "completed", job
    out_file = ckpt_dir / "Merged_AB.safetensors"
    assert out_file.is_file()
    # Ensure no leftover .part files
    assert not list(ckpt_dir.glob("*.part"))

    # Save Current Active Model: dry-run + real streaming assembly with VAE + CLIP-L + CLIP-G
    dry_sa = client.post("/api/merge/save-active", json={
        "checkpoint_path": str(a),
        "override_paths": [str(vae), str(te1), str(te2)],
        "dry_run": True,
    })
    assert dry_sa.status_code == 200
    assert dry_sa.json()["total_replaced_keys"] == 3
    assert dry_sa.json()["shape_mismatches"] == []

    run_sa = client.post("/api/merge/save-active", json={
        "checkpoint_path": str(a),
        "override_paths": [str(vae), str(te1), str(te2)],
        "output_name": "ModelA_Baked_All",
        "precision": "fp32",
        "dry_run": False,
    })
    assert run_sa.status_code == 200
    sa_job = _wait_job(client, run_sa.json()["job_id"])
    assert sa_job["status"] == "completed", sa_job
    baked_all = ckpt_dir / "ModelA_Baked_All.safetensors"
    ta, hdr_a = read_f32_tensors(baked_all)
    assert ta["first_stage_model.encoder.conv_in.weight"][0] == pytest.approx(8.5, abs=1e-4)
    assert ta["conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight"][0] == pytest.approx(6.5, abs=1e-4)
    assert ta["conditioner.embedders.1.model.token_embedding.weight"][0] == pytest.approx(7.5, abs=1e-4)
    assert "plinth_saved_active_model" in hdr_a.get("__metadata__", {})

    # Duplicate role rejected (two VAEs)
    dup_sa = client.post("/api/merge/save-active", json={
        "checkpoint_path": str(a),
        "override_paths": [str(vae), str(vae)],
        "dry_run": True,
    })
    assert dup_sa.status_code == 400

    # Presets CRUD
    sp = client.post("/api/merge/presets", json={"name": "Realism Blend", "method": "slerp", "alpha": 0.4})
    assert sp.status_code == 200
    assert any(p["name"] == "Realism Blend" for p in client.get("/api/merge/presets").json()["presets"])
    dp = client.delete("/api/merge/presets/Realism Blend")
    assert dp.status_code == 200

    # normalize_txt2img_overrides preserves forge_additional_modules cleanly
    norm = normalize_txt2img_overrides({
        "prompt": "test",
        "override_settings": {
            "sd_vae": "Automatic",
            "forge_additional_modules": ["sdxl_vae.safetensors", "clip_l.safetensors", ""],
        },
    })
    assert "sd_vae" not in norm["override_settings"]
    assert norm["override_settings"]["forge_additional_modules"] == ["sdxl_vae.safetensors", "clip_l.safetensors"]
