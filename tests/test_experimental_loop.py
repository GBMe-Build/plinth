"""Comprehensive unit and API tests for Experimental Training (backend + GPU mutual exclusion)."""

from __future__ import annotations

import io
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import get_paths
from app.main import app
from app.services import experimental_loop as el
from app.services.gpu_coordinator import GpuBusyError, gpu_coordinator
from app.services.train_helpers import compute_latent_cache_key
from app.state import project_store
from tests.test_train_worker_imports import find_undefined_names


def _make_rgb_png_bytes(color: tuple[int, int, int] = (120, 140, 160), size: tuple[int, int] = (64, 64)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_fake_project(slug: str, num_photos: int = 12) -> None:
    dirs = project_store.ensure_project_dirs(slug)
    cdir = project_store.get_cropped_subset_dir(slug, 10, "ohwx person")
    cdir.mkdir(parents=True, exist_ok=True)
    raw = _make_rgb_png_bytes()
    images = []
    for i in range(num_photos):
        img_id = f"img{i:02d}"
        fname = f"img_{i:02d}.png"
        (dirs["raw"] / fname).write_bytes(raw)
        (cdir / fname).write_bytes(raw)
        (cdir / f"img_{i:02d}.txt").write_text(f"ohwx person, studio portrait {i}", encoding="utf-8")
        images.append(
            {
                "id": img_id,
                "raw_filename": fname,
                "cropped": True,
                "cropped_filename": fname,
                "caption": f"ohwx person, studio portrait {i}",
                "cropped_width": 64,
                "cropped_height": 64,
            }
        )
    project_store.save_project(
        slug,
        {
            "slug": slug,
            "name": f"Project {slug}",
            "trigger_word": "ohwx person",
            "model_family": "sdxl",
            "cropped_dir": str(cdir),
            "images": images,
        },
    )


def _create_fake_ckpt(filename: str) -> Path:
    p = get_paths()["checkpoints"] / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"fake-ckpt")
    return p


def _create_fake_lora(filename: str) -> Path:
    p = get_paths()["loras"] / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"original-lora-bytes")
    return p


class FakeExperimentalAdapter(el.ExperimentalWorkerAdapter):
    """CPU-only deterministic adapter for fast end-to-end loop tests."""

    def __init__(self, *, slow_delay: float = 0.0, fail_aux: bool = False) -> None:
        super().__init__(aux=el.AuxModelsAdapter(auto_download=False))
        self.slow_delay = slow_delay
        self.fail_aux = fail_aux
        self.gen_count = 0
        self.train_calls: list[dict[str, Any]] = []

    def ensure_ready(self) -> None:
        if self.fail_aux:
            raise el.AuxModelUnavailableError("Missing YuNet/SFace/CLIP aux models.")

    def generate_image(
        self,
        *,
        checkpoint_path: Path,
        lora_path: Optional[Path],
        lora_weight: float,
        spec: dict[str, Any],
        offload_unet: bool,
    ) -> Image.Image:
        if self.slow_delay > 0:
            time.sleep(self.slow_delay)
        self.gen_count += 1
        c = (self.gen_count * 17) % 200 + 30
        return Image.new("RGB", (64, 64), (c, (c + 40) % 255, (c + 80) % 255))

    def analyze_image(self, img: Image.Image) -> dict[str, Any]:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        seed_val = int(arr[0, 0, 0]) + int(arr[0, 0, 1]) * 3
        rng = np.random.default_rng(seed_val)
        # Identity vector close to [1, 0, 0, ...] so gates & probes pass cleanly
        base_sf = np.zeros(16, dtype=np.float32)
        base_sf[0] = 0.98
        noise = rng.normal(0.0, 0.02, size=16).astype(np.float32)
        sf = base_sf + noise
        sf /= np.linalg.norm(sf)

        clip_v = rng.normal(0.0, 1.0, size=16).astype(np.float32)
        clip_v /= np.linalg.norm(clip_v)
        lat = rng.normal(0.0, 1.0, size=16).astype(np.float32)
        lat /= np.linalg.norm(lat)
        return {
            "face_boxes": [(10, 10, 30, 30)],  # 900 / 4096 = 22% >= 3%
            "image_area": 4096.0,
            "sface_emb": sf,
            "clip_emb": clip_v,
            "clip_aesthetic": float(rng.uniform(-1.0, 1.0)),
            "latent_16x16": lat,
            "sharpness": 0.12,
            "saturation": 0.35,
        }

    def train_round(
        self,
        *,
        run_id: str,
        round_idx: int,
        checkpoint_path: Path,
        starting_lora_path: Optional[Path],
        start_mode: str,
        real_images: Sequence[Path],
        synthetic_items: Sequence[dict[str, Any]],
        out_lora_path: Path,
        out_resume_path: Path,
        manifest_hash: str,
        rated_pairs: Sequence[dict[str, Any]],
        offload_unet: bool,
        real_captions: Optional[Sequence[str]] = None,
        trigger_word: str = "",
        dataset_manifest_hash: str = "",
        on_step: Optional[Callable[[int, int], None]] = None,
        stop_event: Optional[Any] = None,
    ) -> dict[str, Any]:
        out_lora_path.parent.mkdir(parents=True, exist_ok=True)
        out_lora_path.write_bytes(f"trained-round-{round_idx}".encode("utf-8"))
        out_resume_path.write_bytes(b"resume-state")
        cache_key = compute_latent_cache_key(
            dataset_sha="ds_fake",
            vae_fp=checkpoint_path.name,
            target_w=832,
            target_h=1152,
            enable_bucket=True,
            bucket_no_upscale=False,
            max_bucket_area=0,
            enable_face_loss_mask=True,
            face_loss_weight=el.DEFAULT_FACE_MASK_WEIGHT,
            pref_manifest_hash=manifest_hash,
            exp_round=round_idx,
        )
        info = {
            "round": round_idx,
            "cache_key": cache_key,
            "manifest_hash": manifest_hash,
            "synthetic_count": len(synthetic_items),
            "offload_unet": offload_unet,
        }
        self.train_calls.append(info)
        if on_step:
            on_step(150, 150)
        return info


# ---------------------------------------------------------------------------
# 1. Pure Unit Tests
# ---------------------------------------------------------------------------


def test_vram_tier_defaults():
    high = el.get_vram_tier_defaults(48.0)
    assert high["candidates_per_round"] == 48
    assert high["offload_unet"] is False
    assert high["rounds"] == 3 and high["max_rounds"] == 5
    assert high["resolution"] == "832x1152"

    mid = el.get_vram_tier_defaults(16.0)
    assert mid["candidates_per_round"] == 32
    assert mid["offload_unet"] is True

    low = el.get_vram_tier_defaults(12.0)
    assert low["candidates_per_round"] == 24
    assert low["offload_unet"] is True


def test_family_configs_via_detect_model_family(temp_workspace: Path):
    ckpt_sdxl = _create_fake_ckpt("juggernaut_xl_v9.safetensors")
    ckpt_pony = _create_fake_ckpt("autismmix_pony_v1.safetensors")
    ckpt_ill = _create_fake_ckpt("noobai_illustrious_xl.safetensors")
    ckpt_flux = _create_fake_ckpt("flux_dev.safetensors")

    assert el.detect_checkpoint_family(ckpt_sdxl) == "sdxl"
    assert el.detect_checkpoint_family(ckpt_pony) == "pony"
    assert el.detect_checkpoint_family(ckpt_ill) == "illustrious"
    assert el.detect_checkpoint_family(ckpt_flux) == "flux_dit"

    sdxl_cfg = el.get_family_gen_config("sdxl")
    assert sdxl_cfg["cfg"] == 6.0 and sdxl_cfg["steps"] == 28 and sdxl_cfg["style"] == "natural"
    pony_cfg = el.get_family_gen_config("pony")
    assert pony_cfg["cfg"] == 4.5 and pony_cfg["steps"] == 24
    assert pony_cfg["prefix"].startswith("score_9, score_8_up, score_7_up")
    ill_cfg = el.get_family_gen_config("illustrious")
    assert ill_cfg["cfg"] == 5.5 and ill_cfg["steps"] == 24
    assert ill_cfg["prefix"].startswith("masterpiece, best quality, newest")

    with pytest.raises(ValueError, match="not supported|isn't supported"):
        el.get_family_gen_config("flux_dit")


def test_synthetic_cap_clamp_and_loss_weights():
    assert el.clamp_synthetic_cap(10) == 25
    assert el.clamp_synthetic_cap(35) == 35
    assert el.clamp_synthetic_cap(80) == 40
    # 20 real images at 40% cap -> max 13 synthetic (13 / 33 = 39.4% <= 40%, real 60.6% >= 60%)
    max_syn = el.max_synthetic_count_for_mix(20, 80)
    assert max_syn == 13
    assert 20 / (20 + max_syn) >= 0.60

    assert el.compute_loss_weight_for_item(False, 0.5) == 1.0
    assert el.compute_loss_weight_for_item(True, 0.2) == pytest.approx(0.25)
    assert el.compute_loss_weight_for_item(True, 0.8) == pytest.approx(0.40)
    assert el.compute_loss_weight_for_item(True, 1.5) == pytest.approx(0.50)


def test_deterministic_seeds_sizes_and_prompt_axis_caps():
    s1 = el.derive_candidate_seed("run_abc", 1, 7)
    s2 = el.derive_candidate_seed("run_abc", 1, 7)
    s3 = el.derive_candidate_seed("run_abc", 2, 7)
    assert s1 == s2 and s1 != s3 and s1 > 0

    specs = el.sample_round_prompts(
        run_id="run_abc",
        round_idx=1,
        count=24,
        trigger="ohwx person",
        family="sdxl",
    )
    assert len(specs) == 24
    # Verify max 2 uses per value per axis when count <= 2 * len(axis) (12 * 2 = 24)
    for axis_name in el.PROMPT_AXES:
        counts = Counter(sp["axes"][axis_name] for sp in specs)
        assert max(counts.values()) <= 2, f"Axis {axis_name} exceeded max 2 uses: {counts}"
    for sp in specs:
        assert 0.7 <= sp["lora_weight"] <= 1.0
        assert "ohwx person" in sp["prompt"]
        assert (sp["width"], sp["height"]) in {(832, 1152), (1024, 1024), (1152, 832)}


def test_latent_cache_key_includes_round_and_manifest_hash():
    base = dict(
        dataset_sha="ds1",
        vae_fp="vae1",
        target_w=832,
        target_h=1152,
        enable_bucket=True,
        bucket_no_upscale=False,
        max_bucket_area=0,
        enable_face_loss_mask=True,
        face_loss_weight=2.25,
    )
    k_none = compute_latent_cache_key(**base, pref_manifest_hash="mh1")
    k_r1 = compute_latent_cache_key(**base, pref_manifest_hash="mh1", exp_round=1)
    k_r2 = compute_latent_cache_key(**base, pref_manifest_hash="mh1", exp_round=2)
    k_mh2 = compute_latent_cache_key(**base, pref_manifest_hash="mh2", exp_round=1)
    assert len({k_none, k_r1, k_r2, k_mh2}) == 4


def test_five_gates_and_preference_damping():
    centroid = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    real_cosines = [0.70, 0.75, 0.80, 0.85, 0.90]  # p10 = 0.72 -> rel_thresh = 0.69
    buf = [el.build_mixed_embedding([1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0])]

    cands = [
        # Gate 1 rejects
        {"id": "no_face", "face_boxes": [], "image_area": 10000, "sface_emb": centroid, "clip_emb": centroid, "latent_16x16": centroid, "clip_aesthetic": 0.5},
        {"id": "two_faces", "face_boxes": [(0, 0, 40, 40), (50, 0, 40, 40)], "image_area": 10000, "sface_emb": centroid, "clip_emb": centroid, "latent_16x16": centroid, "clip_aesthetic": 0.5},
        {"id": "tiny_face", "face_boxes": [(0, 0, 10, 10)], "image_area": 10000, "sface_emb": centroid, "clip_emb": centroid, "latent_16x16": centroid, "clip_aesthetic": 0.5},
        # Gate 2 reject (< 0.45)
        {"id": "low_id", "face_boxes": [(0, 0, 40, 40)], "image_area": 10000, "sface_emb": np.array([0.2, 0.98, 0, 0]), "clip_emb": centroid, "latent_16x16": centroid, "clip_aesthetic": 0.5},
        # Gate 3 reject (>= 0.45 but < 0.69)
        {"id": "below_p10", "face_boxes": [(0, 0, 40, 40)], "image_area": 10000, "sface_emb": np.array([0.55, 0.835, 0, 0]), "clip_emb": centroid, "latent_16x16": centroid, "clip_aesthetic": 0.5},
    ]
    # Add 10 valid candidates spanning varying CLIP angles so p35-p90 band filters low & high ends
    for i in range(10):
        ang = (i / 9.0) * 1.4  # 0 to ~80 degrees
        clip_v = np.array([np.cos(ang), np.sin(ang), 0.0, 0.0], dtype=np.float32)
        cands.append(
            {
                "id": f"ok_{i}",
                "face_boxes": [(0, 0, 40, 40)],
                "image_area": 10000,
                "sface_emb": np.array([0.9, 0.435, 0, 0], dtype=np.float32),
                "clip_emb": clip_v,
                "latent_16x16": clip_v,
                "user_rating": 1 if i == 5 else (-1 if i == 6 else None),
                "clip_aesthetic": 0.1 * i,
            }
        )

    out = el.evaluate_candidates_gates(
        cands,
        real_centroid=centroid,
        real_cosines=real_cosines,
        buffer_embeddings=buf,
        pref_strength="high",
        pref_source="auto",
        spread_now=1.0,
        spread_round0=1.0,
        accept_max=3,
    )
    by_id = {r["id"]: r for r in out["results"]}
    assert by_id["no_face"]["reason"] == "no_face"
    assert by_id["two_faces"]["reason"] == "multiple_faces"
    assert by_id["tiny_face"]["reason"] == "face_too_small"
    assert by_id["low_id"]["reason"] == "low_identity"
    assert by_id["below_p10"]["reason"] == "below_real_p10"
    assert by_id["ok_0"]["reason"] == "too_similar"
    assert by_id["ok_9"]["reason"] == "too_different"
    assert out["accepted_count"] == 3
    # Direct 👍 rating overrides Auto proxy -> uses full w (0.3) instead of half (0.15)
    assert by_id["ok_5"]["pref_weight"] == pytest.approx(0.3)

    # Spread damping: < 0.85x round 0 zeroes w; 0.90x scales w by 0.90
    assert el.compute_effective_pref_weight(
        pref_strength="high", uses_auto_proxy=False, spread_now=0.80, spread_round0=1.0
    ) == 0.0
    assert el.compute_effective_pref_weight(
        pref_strength="medium", uses_auto_proxy=True, spread_now=0.90, spread_round0=1.0
    ) == pytest.approx(0.2 * 0.5 * 0.90)


def test_probes_rollback_and_early_stop():
    probes = el.build_probe_specs("sdxl", "ohwx person")
    assert len(probes) == 12
    assert len({p["id"] for p in probes}) == 12

    base = {
        "identity_mean": 0.80,
        "identity_pass_rate": 1.0,
        "diversity": 0.50,
        "per_probe_cosines": [0.80] * 12,
        "mean_sharpness": 0.10,
        "mean_saturation": 0.40,
    }
    real_stats = {"mean_sharpness": 0.10, "mean_saturation": 0.40}

    # Clean round -> no rollback
    rb, reasons = el.check_rollback(prev_metrics=base, curr_metrics=base, round0_metrics=base, real_image_stats=real_stats)
    assert rb is False and reasons == []

    # 1. Identity mean drop > 0.02
    rb, _ = el.check_rollback(prev_metrics=base, curr_metrics={**base, "identity_mean": 0.77}, round0_metrics=base, real_image_stats=real_stats)
    assert rb is True
    # 2. Single probe drop > 0.08
    bad_p = [0.80] * 11 + [0.70]
    rb, _ = el.check_rollback(prev_metrics=base, curr_metrics={**base, "per_probe_cosines": bad_p}, round0_metrics=base, real_image_stats=real_stats)
    assert rb is True
    # 3. Pass rate < 80%
    rb, _ = el.check_rollback(prev_metrics=base, curr_metrics={**base, "identity_pass_rate": 0.75}, round0_metrics=base, real_image_stats=real_stats)
    assert rb is True
    # 4. Diversity < 0.90x round 0
    rb, _ = el.check_rollback(prev_metrics=base, curr_metrics={**base, "diversity": 0.44}, round0_metrics=base, real_image_stats=real_stats)
    assert rb is True
    # 5a. Sharpness drift > 15%
    rb, _ = el.check_rollback(prev_metrics=base, curr_metrics={**base, "mean_sharpness": 0.12}, round0_metrics=base, real_image_stats=real_stats)
    assert rb is True
    # 5b. Saturation drift > 15%
    rb, _ = el.check_rollback(prev_metrics=base, curr_metrics={**base, "mean_saturation": 0.30}, round0_metrics=base, real_image_stats=real_stats)
    assert rb is True

    # Early stop triggers
    assert el.check_early_stop([], 3) == (True, "fewer_than_4_candidates")
    assert el.check_early_stop([{"rolled_back": True}, {"rolled_back": True}], 8) == (True, "consecutive_rollbacks")
    assert el.check_early_stop(
        [
            {"rolled_back": False, "identity_gain": 0.001, "diversity_gain_pct": 0.01},
            {"rolled_back": False, "identity_gain": 0.002, "diversity_gain_pct": 0.005},
        ],
        8,
    ) == (True, "plateau")
    assert el.check_early_stop(
        [{"rolled_back": False, "identity_gain": 0.02, "diversity_gain_pct": 0.05}],
        8,
    ) == (False, "")


def test_aux_models_hard_fail_without_silent_pil_fallback(temp_workspace: Path):
    aux = el.AuxModelsAdapter(aux_dir=temp_workspace / "models" / "aux", auto_download=False)
    with pytest.raises(el.AuxModelUnavailableError):
        aux.ensure_models_ready()


# ---------------------------------------------------------------------------
# 2. API Contract, Persistence, Never-Overwrite, Path Traversal, GPU Busy
# ---------------------------------------------------------------------------


def test_experimental_api_end_to_end_and_rollback_and_use_round(temp_workspace: Path):
    gpu_coordinator.reset()
    el.experimental_loop_manager.reset_for_tests()
    fake = FakeExperimentalAdapter()
    el.experimental_loop_manager.set_adapter(fake)

    _create_fake_project("demo_subj", num_photos=12)
    _create_fake_ckpt("base_sdxl.safetensors")
    orig_lora = _create_fake_lora("subject_v1.safetensors")

    client = TestClient(app)

    # Options
    r_opt = client.get("/api/experimental/options")
    assert r_opt.status_code == 200
    opts = r_opt.json()
    assert opts["ok"] is True
    assert any(p["id"] == "demo_subj" for p in opts["datasets"]["projects"])
    assert any(c["name"] == "base_sdxl.safetensors" for c in opts["checkpoints"])
    assert any(l["filename"] == "subject_v1.safetensors" for l in opts["loras"])

    # Start 2 rounds with 10 candidates
    r_start = client.post(
        "/api/experimental/start",
        json={
            "dataset_kind": "project",
            "dataset_id": "demo_subj",
            "checkpoint": "base_sdxl.safetensors",
            "start_mode": "continue",
            "starting_lora": str(orig_lora),
            "rounds": 2,
            "candidates_per_round": 16,
            "accept_max": 6,
            "synthetic_cap_pct": 35,
            "pref_source": "auto",
            "pref_strength": "medium",
        },
    )
    assert r_start.status_code == 200, r_start.text
    run_id = r_start.json()["run_id"]
    assert run_id

    # Wait for background loop to finish
    deadline = time.time() + 15.0
    st = {}
    while time.time() < deadline:
        st = client.get("/api/experimental/status").json()
        if st["status"] in ("completed", "error", "stopped"):
            break
        time.sleep(0.05)

    assert st["status"] == "completed", st
    assert len(st["snapshots"]) >= 2
    assert "probes_w07" in st["snapshots"][0]
    assert len(st["candidates"]) >= 10
    assert (get_paths()["experimental"] / run_id / "round_01" / "manifest.json").is_file()

    # Candidate serving + path traversal rejection
    first_file = st["candidates"][0]["file"]
    r_img = client.get(f"/api/experimental/candidate/{run_id}/{first_file}")
    assert r_img.status_code == 200
    assert r_img.headers["content-type"].startswith("image/png")
    r_bad = client.get(f"/api/experimental/candidate/{run_id}/..%2Fmanifest.json")
    assert r_bad.status_code in (400, 404)

    # Rollback to Round 0 (later rounds kept, marked inactive)
    r_rb = client.post("/api/experimental/rollback", json={"round": 0})
    assert r_rb.status_code == 200
    rb_st = r_rb.json()
    assert rb_st["status"] == "rolled_back"
    assert rb_st["active_round"] == 0
    assert any(s["round"] == 1 and s["inactive"] is True for s in rb_st["snapshots"])

    # Use round -> copies to loras/ as <name>_r1.safetensors and NEVER overwrites
    r_use1 = client.post("/api/experimental/use-round", json={"round": 1})
    assert r_use1.status_code == 200
    f1 = r_use1.json()["filename"]
    assert f1 == "subject_v1_r1.safetensors"

    r_use2 = client.post("/api/experimental/use-round", json={"round": 1})
    assert r_use2.status_code == 200
    f2 = r_use2.json()["filename"]
    assert f2 == "subject_v1_r1_2.safetensors"
    # Original untouched
    assert orig_lora.read_bytes() == b"original-lora-bytes"


def test_gpu_coordinator_mutual_exclusion_returns_gpu_busy(temp_workspace: Path):
    gpu_coordinator.reset()
    el.experimental_loop_manager.reset_for_tests()
    _create_fake_project("busy_subj", num_photos=12)
    _create_fake_ckpt("base_sdxl.safetensors")
    orig_lora = _create_fake_lora("busy_v1.safetensors")

    client = TestClient(app)

    # Case A: While Experimental owns GPU, Generate, Upscale, and Training all get GPU busy
    slow_fake = FakeExperimentalAdapter(slow_delay=0.05)
    el.experimental_loop_manager.set_adapter(slow_fake)
    r_start = client.post(
        "/api/experimental/start",
        json={
            "dataset_kind": "project",
            "dataset_id": "busy_subj",
            "checkpoint": "base_sdxl.safetensors",
            "start_mode": "continue",
            "starting_lora": str(orig_lora),
            "rounds": 2,
            "candidates_per_round": 10,
        },
    )
    assert r_start.status_code == 200

    try:
        # Generate blocked with 409 GPU busy
        r_gen = client.post("/api/native/txt2img/jobs", json={"prompt": "test", "checkpoint": "base_sdxl.safetensors"})
        assert r_gen.status_code == 409
        assert "gpu busy" in r_gen.json()["detail"].lower()

        # Upscale blocked with 409 GPU busy
        r_up = client.post(
            "/api/upscale/jobs",
            files={"file": ("p.png", _make_rgb_png_bytes(), "image/png")},
            data={"scale": "2.0"},
        )
        assert r_up.status_code == 409
        assert "gpu busy" in r_up.json()["detail"].lower()

        # Training blocked with GpuBusyError
        with pytest.raises(GpuBusyError, match="GPU busy"):
            gpu_coordinator.acquire_for_heavy_task("training", detail="other")
    finally:
        client.post("/api/experimental/stop")
        deadline = time.time() + 10.0
        while time.time() < deadline and el.experimental_loop_manager.is_active():
            time.sleep(0.05)

    # Case B: While Training owns GPU, Experimental start fails with 409 GPU busy
    gpu_coordinator.reset()
    gpu_coordinator.register_live_checker("training", lambda: True)
    try:
        gpu_coordinator.acquire_for_heavy_task("training", detail="active_train")
        r_exp = client.post(
            "/api/experimental/start",
            json={
                "dataset_kind": "project",
                "dataset_id": "busy_subj",
                "checkpoint": "base_sdxl.safetensors",
                "start_mode": "continue",
                "starting_lora": str(orig_lora),
            },
        )
        assert r_exp.status_code == 409
        assert "gpu busy" in r_exp.json()["detail"].lower()
    finally:
        gpu_coordinator.register_live_checker("training", lambda: False)
        gpu_coordinator.reset()


def test_ast_no_undefined_names_and_dom_ids_unique():
    repo_root = Path(__file__).resolve().parent.parent
    for rel in (
        "app/services/experimental_loop.py",
        "app/services/experimental_worker.py",
        "app/services/train_helpers.py",
        "app/routes_experimental.py",
        "app/services/gpu_coordinator.py",
    ):
        src = (repo_root / rel).read_text(encoding="utf-8")
        assert find_undefined_names(src, rel) == [], f"Undefined names in {rel}"

    html = (repo_root / "app/static/index.html").read_text(encoding="utf-8")
    ids = re.findall(r'\bid="([^"]+)"', html)
    dupes = {k: v for k, v in Counter(ids).items() if v > 1}
    assert dupes == {}, f"Duplicate DOM IDs in index.html: {dupes}"


def test_real_trainer_project_crops_captions_thumbnails_and_no_crops_error(temp_workspace: Path):
    client = TestClient(app)

    # Create a real Trainer project through the normal API
    r_create = client.post(
        "/api/projects",
        json={
            "name": "Dataset Alpha",
            "trigger_word": "sks subject",
            "training_goal": "person",
            "model_family": "sdxl",
            "target_width": 832,
            "target_height": 1152,
        },
    )
    assert r_create.status_code == 200
    slug = r_create.json()["project"]["slug"]

    # Upload 10 raw images via normal API
    raw_bytes = _make_rgb_png_bytes((110, 130, 150), size=(256, 256))
    files = [("files", (f"photo_{i:02d}.png", raw_bytes, "image/png")) for i in range(10)]
    r_up = client.post(f"/api/projects/{slug}/images", files=files)
    assert r_up.status_code == 200
    uploaded = r_up.json()["images"]
    assert len(uploaded) == 10

    # Before crops: resolve_dataset_items MUST error without falling back to raw/
    with pytest.raises(ValueError, match="Apply crops in LoRA Trainer Step 2 first."):
        el.resolve_dataset_items("project", slug)

    r_opts_pre = client.get("/api/experimental/options")
    assert r_opts_pre.status_code == 200
    proj_pre = next(p for p in r_opts_pre.json()["datasets"]["projects"] if p["id"] == slug)
    assert proj_pre["image_count"] == 0
    assert proj_pre["needs_crops"] is True
    assert proj_pre["thumbnails"] == []

    # Apply crops via normal API
    r_crop = client.post(f"/api/projects/{slug}/crop", json={"crops": []})
    assert r_crop.status_code == 200

    # Add captions beside cropped files
    proj_loaded = project_store.load_project(slug)
    assert proj_loaded is not None
    cdir = Path(proj_loaded["cropped_dir"])
    for idx, im in enumerate(proj_loaded["images"]):
        cfname = im["cropped_filename"]
        (cdir / f"{Path(cfname).stem}.txt").write_text(f"sks subject, close-up portrait {idx}", encoding="utf-8")

    # Resolve cropped dataset + captions deterministically
    info1 = el.resolve_dataset_items("project", slug)
    info2 = el.resolve_dataset_items("project", slug)
    assert len(info1["items"]) == 10
    assert [it["filename"] for it in info1["items"]] == [it["filename"] for it in info2["items"]]
    assert all(Path(it["path"]).parent == cdir for it in info1["items"])
    assert all("close-up portrait" in it["caption"] for it in info1["items"])
    assert info1["manifest_hash"] == info2["manifest_hash"]

    # Options exposes cropped count and real working thumbnail routes (HTTP 200)
    r_opts = client.get("/api/experimental/options")
    assert r_opts.status_code == 200
    proj_opt = next(p for p in r_opts.json()["datasets"]["projects"] if p["id"] == slug)
    assert proj_opt["image_count"] == 10
    assert proj_opt["needs_crops"] is False
    assert len(proj_opt["thumbnails"]) == 8
    for thumb_url in proj_opt["thumbnails"]:
        assert thumb_url.startswith(f"/api/projects/{slug}/images/")
        assert thumb_url.endswith("/cropped")
        r_th = client.get(thumb_url)
        assert r_th.status_code == 200


def test_snapshot_dataset_resolution_captions_and_thumbnails(temp_workspace: Path):
    from app.services.pod_datasets import save_project_to_pod

    _create_fake_project("snap_src", num_photos=10)
    proj = project_store.load_project("snap_src")
    assert proj is not None
    snap = save_project_to_pod(proj, Path(proj["cropped_dir"]), snapshot_name="Subject Snapshot A")
    sid = snap["slug"]

    info = el.resolve_dataset_items("snapshot", sid)
    assert len(info["items"]) == 10
    assert info["trigger_word"] == "ohwx person"
    assert all("studio portrait" in it["caption"] for it in info["items"])

    client = TestClient(app)
    r_opts = client.get("/api/experimental/options")
    assert r_opts.status_code == 200
    snap_opt = next(s for s in r_opts.json()["datasets"]["snapshots"] if s["id"] == sid)
    assert snap_opt["image_count"] == 10
    assert len(snap_opt["thumbnails"]) == 8
    r_th = client.get(snap_opt["thumbnails"][0])
    assert r_th.status_code == 200

    # Path traversal protection on snapshot thumbnail route
    r_bad = client.get(f"/api/experimental/snapshot-thumb/{sid}/..%2Fdataset_manifest.json")
    assert r_bad.status_code in (400, 404)


def test_options_resilient_to_broken_project_and_checkpoint(temp_workspace: Path):
    _create_fake_project("good_proj", num_photos=12)
    _create_fake_ckpt("good_sdxl.safetensors")

    # Create a corrupt project.json
    bad_pdir = get_paths()["projects"] / "corrupt_proj"
    bad_pdir.mkdir(parents=True, exist_ok=True)
    (bad_pdir / "project.json").write_text("{not valid json", encoding="utf-8")

    # Create a checkpoint whose header detection raises
    bad_ckpt = get_paths()["checkpoints"] / "broken_ckpt.safetensors"
    bad_ckpt.parent.mkdir(parents=True, exist_ok=True)
    bad_ckpt.write_bytes(b"corrupt")

    orig_detect = el.detect_checkpoint_family

    def _flaky_detect(path: Path, explicit_override: str = "") -> str:
        if path.name == "broken_ckpt.safetensors":
            raise RuntimeError("corrupt safetensors header")
        return orig_detect(path, explicit_override=explicit_override)

    el.detect_checkpoint_family = _flaky_detect  # type: ignore[assignment]
    try:
        client = TestClient(app)
        r = client.get("/api/experimental/options")
        assert r.status_code == 200
        data = r.json()
        assert data["ok"] is True
        assert any(p["id"] == "good_proj" for p in data["datasets"]["projects"])
        assert any(c["filename"] == "good_sdxl.safetensors" for c in data["checkpoints"])
    finally:
        el.detect_checkpoint_family = orig_detect  # type: ignore[assignment]


def test_trained_project_loras_listed_with_best_match_first(temp_workspace: Path):
    _create_fake_project("trained_subj", num_photos=10)
    out_dir = project_store.project_dir("trained_subj") / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    ep5 = out_dir / "trained_subj-000005.safetensors"
    ep10 = out_dir / "trained_subj-000010.safetensors"
    ema = out_dir / "trained_subj-ema.safetensors"
    for p in (ep5, ep10, ema):
        p.write_bytes(b"fake-lora")
    (out_dir / "epoch_scores.json").write_text(
        json.dumps({"recommended_best_epoch": 5, "scores": {"5": 0.88, "10": 0.79}}),
        encoding="utf-8",
    )
    # Also create a symlink in models/loras to verify deduplication
    link_dir = get_paths()["loras"] / "trained_subj"
    link_dir.mkdir(parents=True, exist_ok=True)
    (link_dir / ep5.name).symlink_to(ep5.resolve())

    client = TestClient(app)
    r = client.get("/api/experimental/options")
    assert r.status_code == 200
    loras = r.json()["loras"]
    assert len(loras) == 3
    assert loras[0]["filename"] == ep5.name
    assert loras[0]["is_best_match"] is True
    assert "★" in loras[0]["name"]
    assert "Epoch 5" in loras[0]["name"]


def test_latent_cache_key_changes_with_dataset_manifest_hash(temp_workspace: Path):
    _create_fake_project("hash_subj", num_photos=10)
    info1 = el.resolve_dataset_items("project", "hash_subj")
    k1 = compute_latent_cache_key(
        dataset_sha=info1["manifest_hash"][:16],
        vae_fp="base.safetensors",
        target_w=832,
        target_h=1152,
        enable_bucket=True,
        bucket_no_upscale=False,
        max_bucket_area=0,
        enable_face_loss_mask=True,
        face_loss_weight=el.DEFAULT_FACE_MASK_WEIGHT,
        pref_manifest_hash="m1",
        exp_round=1,
    )
    # Modify a caption file -> manifest hash & latent cache key must change
    first_img = Path(info1["items"][0]["path"])
    first_img.with_suffix(".txt").write_text("ohwx person, outdoor golden hour portrait", encoding="utf-8")
    info2 = el.resolve_dataset_items("project", "hash_subj")
    assert info2["manifest_hash"] != info1["manifest_hash"]
    k2 = compute_latent_cache_key(
        dataset_sha=info2["manifest_hash"][:16],
        vae_fp="base.safetensors",
        target_w=832,
        target_h=1152,
        enable_bucket=True,
        bucket_no_upscale=False,
        max_bucket_area=0,
        enable_face_loss_mask=True,
        face_loss_weight=el.DEFAULT_FACE_MASK_WEIGHT,
        pref_manifest_hash="m1",
        exp_round=1,
    )
    assert k2 != k1


def test_gpu_subprocess_worker_integration_and_stop_and_error(temp_workspace: Path):
    import sys

    el.experimental_loop_manager.reset_for_tests()
    gpu_coordinator.reset()
    _create_fake_project("subproc_subj", num_photos=12)
    _create_fake_ckpt("base_sdxl.safetensors")

    # 1. Success stub worker exercising JSON-lines protocol + state persistence
    ok_worker = temp_workspace / "stub_worker_ok.py"
    ok_worker.write_text(
        """
import argparse, json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()
cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
rdir = Path(cfg["run_dir"])
r0 = rdir / "round_00"
r0.mkdir(parents=True, exist_ok=True)
lora_p = r0 / "stub_r00.safetensors"
lora_p.write_bytes(b"stub-lora")

def emit(ev):
    print("PLINTH_EVENT:" + json.dumps(ev), flush=True)

emit({"event": "progress", "current_round": 0, "phase": "initializing", "phase_label": "Checking images", "progress": 0.1, "progress_text": "Stub checking"})
emit({"event": "snapshot", "round": 0, "identity_mean": 0.85, "diversity": 0.42, "rolled_back": False, "snapshot": {"round": 0, "identity_mean": 0.85, "identity_pass_rate": 1.0, "diversity": 0.42, "kept": 0, "rejected": 0, "rolled_back": False, "rollback_reasons": [], "is_current": True, "is_best": True, "inactive": False, "lora_path": str(lora_p)}})
emit({"event": "finished", "status": "completed", "banner": "Stub completed."})
""",
        encoding="utf-8",
    )

    el.experimental_loop_manager.set_worker_override(python_bin=sys.executable, worker_script=ok_worker)
    try:
        st0 = el.experimental_loop_manager.start(
            {
                "dataset_kind": "project",
                "dataset_id": "subproc_subj",
                "checkpoint": "base_sdxl.safetensors",
                "start_mode": "scratch",
                "rounds": 1,
            }
        )
        assert st0["status"] == "running"
        for _ in range(100):
            st = el.experimental_loop_manager.get_status()
            if st["status"] in ("completed", "error", "stopped"):
                break
            time.sleep(0.05)
        assert st["status"] == "completed", st
        assert len(st["snapshots"]) == 1
        assert st["trends"]["identity"] == [0.85]
        assert gpu_coordinator.get_status()["owner"] == "idle"
    finally:
        el.experimental_loop_manager.reset_for_tests()
        gpu_coordinator.reset()

    # 2. Stop-flag stub worker
    stop_worker = temp_workspace / "stub_worker_stop.py"
    stop_worker.write_text(
        """
import argparse, json, time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()
cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
stop_flag = Path(cfg["stop_flag"])
print("PLINTH_EVENT:" + json.dumps({"event": "progress", "current_round": 1, "phase": "generating", "phase_label": "Making images", "progress": 0.2, "progress_text": "Waiting for stop"}), flush=True)
for _ in range(200):
    if stop_flag.exists():
        print("PLINTH_EVENT:" + json.dumps({"event": "finished", "status": "stopped", "banner": "Stopped cleanly via flag."}), flush=True)
        raise SystemExit(0)
    time.sleep(0.02)
""",
        encoding="utf-8",
    )
    el.experimental_loop_manager.set_worker_override(python_bin=sys.executable, worker_script=stop_worker)
    try:
        el.experimental_loop_manager.start(
            {
                "dataset_kind": "project",
                "dataset_id": "subproc_subj",
                "checkpoint": "base_sdxl.safetensors",
                "start_mode": "scratch",
                "rounds": 1,
            }
        )
        time.sleep(0.15)
        el.experimental_loop_manager.stop()
        for _ in range(100):
            st = el.experimental_loop_manager.get_status()
            if st["status"] in ("stopped", "completed", "error"):
                break
            time.sleep(0.05)
        assert st["status"] == "stopped", st
        assert gpu_coordinator.get_status()["owner"] == "idle"
    finally:
        el.experimental_loop_manager.reset_for_tests()
        gpu_coordinator.reset()

    # 3. Error propagation stub worker
    err_worker = temp_workspace / "stub_worker_err.py"
    err_worker.write_text(
        """
import argparse, json
parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.parse_args()
print("PLINTH_EVENT:" + json.dumps({"event": "error", "error": "Simulated GPU worker failure"}), flush=True)
raise SystemExit(1)
""",
        encoding="utf-8",
    )
    el.experimental_loop_manager.set_worker_override(python_bin=sys.executable, worker_script=err_worker)
    try:
        el.experimental_loop_manager.start(
            {
                "dataset_kind": "project",
                "dataset_id": "subproc_subj",
                "checkpoint": "base_sdxl.safetensors",
                "start_mode": "scratch",
                "rounds": 1,
            }
        )
        for _ in range(100):
            st = el.experimental_loop_manager.get_status()
            if st["status"] in ("error", "completed", "stopped"):
                break
            time.sleep(0.05)
        assert st["status"] == "error", st
        assert "Simulated GPU worker failure" in st["error"]
        assert gpu_coordinator.get_status()["owner"] == "idle"
    finally:
        el.experimental_loop_manager.reset_for_tests()
        gpu_coordinator.reset()


def test_gpu_deps_self_check_and_face_backend_description():
    import sys
    from app.services.train_helpers import describe_face_detection_backend

    # Probing the lightweight web-server venv reports missing GPU deps clearly
    res = el.check_experimental_gpu_deps(force=True, python_bin=sys.executable)
    assert set(res["deps"].keys()) == set(el.REQUIRED_GPU_DEPS)
    assert isinstance(res["missing"], list)
    assert res["ok"] == (len(res["missing"]) == 0)

    face_desc = describe_face_detection_backend()
    assert "summary" in face_desc
    assert "ACTIVE" in face_desc["summary"] or "FALLBACK" in face_desc["summary"]
