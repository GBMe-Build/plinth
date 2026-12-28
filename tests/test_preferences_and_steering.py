"""Comprehensive unit & regression tests for v1 Preferences, Live Steering, and Hybrid DPO Training."""

from __future__ import annotations

import io
import json
import math
import os
import zipfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

from app.services.native_prompt import build_a1111_parameters
from app.services.png_info import parse_a1111_parameters
from app.services.preference_steering import (
    DEFAULT_STEERING_STRENGTH,
    MAX_STEERING_STRENGTH,
    apply_pooled_steering_tensor,
    apply_pooled_steering_vec,
    compute_effective_alpha,
    compute_prompt_hash,
    compute_steering_cutoff_step,
    compute_steering_direction,
    filter_and_weight_ratings,
    infer_model_family,
    normalize_prompt_for_hash,
    strip_lora_tags,
)
from app.services.preferences import PreferenceStore, next_versioned_pref_name
from app.services.train_helpers import (
    ZeroVramDpoReference,
    compute_diffusion_dpo_loss,
    compute_latent_cache_key,
    infer_lora_dim_alpha_from_state,
    load_kohya_lora_safetensors,
    load_starting_lora_into_modules,
    mix_replay_schedule,
    save_kohya_lora_safetensors,
)


def _make_png(path: Path, color: tuple[int, int, int] = (120, 80, 200)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (64, 64), color=color)
    im.save(path, format="PNG")
    return path


# ---------------------------------------------------------------------------
# Part 1: Portable Rating Storage, Toggle, Zip Export/Import-Merge & API
# ---------------------------------------------------------------------------

def test_prompt_hash_strips_loras_and_pony_boilerplate():
    p1 = "score_9, score_8_up, score_7_up, source_pony, rating_safe, portrait of a woman, <lora:my_face:0.8:0.6>"
    p2 = "portrait of a woman, <lora:other_style:1.0>"
    assert normalize_prompt_for_hash(p1) == "portrait of a woman"
    assert compute_prompt_hash(p1) == compute_prompt_hash(p2)
    assert strip_lora_tags("portrait, <lora:abc:0.7>, studio lighting") == "portrait, studio lighting"
    assert infer_model_family("RealTastic_Pro_V2.safetensors", "portrait") == "pony"
    assert infer_model_family("juggernautXL_v9.safetensors", "portrait") == "sdxl"
    # Prompt text must never override checkpoint family
    assert infer_model_family("custom.safetensors", "score_9, score_8_up, portrait") == "sdxl"


def test_rating_crud_toggle_and_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    img1 = _make_png(tmp_path / "plinth" / "gallery" / "img1.png", (10, 20, 30))
    store = PreferenceStore(tmp_path / "preferences")

    # Create up rating
    r1 = store.rate_image({
        "image_ref": "/api/gallery/img1/image",
        "verdict": "up",
        "source": "generate",
        "params": {"prompt": "score_9, woman in park", "checkpoint": "RealTastic_Pro_V2.safetensors", "seed": 123},
    })
    assert r1["action"] == "created"
    assert r1["verdict"] == "up"
    assert r1["up"] == 1 and r1["down"] == 0
    assert r1["record"]["image_sha256"] != ""
    assert r1["record"]["model_family"] == "pony"

    # Clicking opposite verdict updates it
    r2 = store.rate_image({
        "image_ref": "/api/gallery/img1/image",
        "verdict": "down",
        "source": "gallery",
        "params": {"prompt": "score_9, woman in park", "checkpoint": "RealTastic_Pro_V2.safetensors", "seed": 123},
    })
    assert r2["action"] == "updated"
    assert r2["verdict"] == "down"
    assert r2["up"] == 0 and r2["down"] == 1

    # Re-clicking same verdict clears it (mutually exclusive toggle)
    r3 = store.rate_image({"image_ref": "/api/gallery/img1/image", "verdict": "down"})
    assert r3["action"] == "cleared"
    assert r3["verdict"] is None
    assert r3["total"] == 0

    # Reload from disk
    store.rate_image({"image_ref": "/api/gallery/img1/image", "verdict": "up", "params": {"prompt": "a"}})
    store2 = PreferenceStore(tmp_path / "preferences")
    assert store2.get_summary()["up"] == 1
    store2.clear_ratings()
    assert store2.get_summary()["total"] == 0


def test_zip_export_import_merge_and_zip_slip_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    _make_png(tmp_path / "plinth" / "gallery" / "a.png", (200, 10, 10))
    _make_png(tmp_path / "plinth" / "gallery" / "b.png", (10, 200, 10))

    store_a = PreferenceStore(tmp_path / "prefs_a")
    store_a.rate_image({
        "image_ref": "/api/gallery/a/image",
        "verdict": "up",
        "params": {"prompt": "sunset portrait", "checkpoint": "RealTastic_Pro_V2.safetensors"},
        "timestamp": "2026-12-20T10:00:00Z",
    })
    store_a.rate_image({
        "image_ref": "/api/gallery/b/image",
        "verdict": "down",
        "params": {"prompt": "sunset portrait", "checkpoint": "RealTastic_Pro_V2.safetensors"},
        "timestamp": "2026-12-20T12:00:00Z",
    })
    zip_bytes = store_a.export_zip_bytes()

    # Verify zip contains ratings.jsonl + images/
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = zf.namelist()
        assert "ratings.jsonl" in names
        assert any(n.startswith("images/") for n in names)

    # Store B already has image 'a' rated 'down' with an OLDER timestamp, and image 'b' rated 'up' with a NEWER timestamp
    store_b = PreferenceStore(tmp_path / "prefs_b")
    store_b.rate_image({
        "image_ref": "/api/gallery/a/image",
        "verdict": "down",
        "params": {"prompt": "sunset portrait"},
        "timestamp": "2026-12-19T10:00:00Z",  # older -> should be overwritten by imported 'up'
    })
    store_b.rate_image({
        "image_ref": "/api/gallery/b/image",
        "verdict": "up",
        "params": {"prompt": "sunset portrait"},
        "timestamp": "2026-12-25T10:00:00Z",  # newer -> should be kept as 'up'
    })

    merge_res = store_b.import_zip_bytes(zip_bytes)
    assert merge_res["updated"] == 1
    assert merge_res["skipped"] == 1
    assert merge_res["conflicts_kept_newest"] == 2
    assert merge_res["total_up"] == 2
    assert merge_res["total_down"] == 0

    # Zip-slip guard: reject '..' traversal and absolute paths
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../escape.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe zip entry"):
        store_b.import_zip_bytes(bad_buf.getvalue())

    bad_abs = io.BytesIO()
    with zipfile.ZipFile(bad_abs, "w") as zf:
        zf.writestr("/etc/passwd", "nope")
    with pytest.raises(ValueError, match="Unsafe zip entry"):
        store_b.import_zip_bytes(bad_abs.getvalue())


def test_prepare_training_mode_a_and_mode_b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    gal = tmp_path / "plinth" / "gallery"
    for i in range(6):
        _make_png(gal / f"im_{i}.png", (i * 30, 50, 100))

    store = PreferenceStore(tmp_path / "preferences")
    # 3 up on same prompt (triggers pose-lock >50% warning), 1 down paired on same prompt, 1 unpaired down, 1 up on another prompt
    store.rate_image({"image_ref": "/api/gallery/im_0/image", "verdict": "up", "params": {"prompt": "woman smiling, <lora:foo:0.8>", "seed": 100}})
    store.rate_image({"image_ref": "/api/gallery/im_1/image", "verdict": "up", "params": {"prompt": "woman smiling", "seed": 102}})
    store.rate_image({"image_ref": "/api/gallery/im_2/image", "verdict": "up", "params": {"prompt": "woman smiling", "seed": 104}})
    store.rate_image({"image_ref": "/api/gallery/im_3/image", "verdict": "down", "params": {"prompt": "woman smiling", "seed": 105}})
    store.rate_image({"image_ref": "/api/gallery/im_4/image", "verdict": "down", "params": {"prompt": "unmatched prompt", "seed": 200}})
    store.rate_image({"image_ref": "/api/gallery/im_5/image", "verdict": "up", "params": {"prompt": "studio portrait", "seed": 300}})

    # Mode (a): New LoRA
    res_a = store.prepare_training_project({"mode": "new", "name": "taste_v1", "base_checkpoint": "RealTastic_Pro_V2.safetensors"})
    assert res_a["summary"]["pairs"] == 1
    assert res_a["summary"]["unpaired_up"] == 3
    assert res_a["summary"]["skipped_unpaired_down"] == 1
    assert res_a["summary"]["has_dpo"] is True
    assert any("unpaired" in w.lower() for w in res_a["warnings"])
    assert any("pose-lock" in w.lower() for w in res_a["warnings"])
    assert res_a["recommended_overrides"]["text_encoder_lr"] == 0.0  # DPO active -> TE off
    assert res_a["recommended_overrides"]["unet_lr"] == 8e-5
    assert res_a["recommended_overrides"]["network_dim"] == 16  # < 15 items -> 16/8
    assert Path(res_a["manifest_path"]).is_file()
    # Caption must have <lora:...> stripped
    assert "<lora:" not in res_a["manifest"]["pairs"][0]["caption"]

    # Mode (b): Continue Existing LoRA with versioned output naming + replay dir
    lora_file = tmp_path / "models" / "loras" / "alice_person.safetensors"
    save_kohya_lora_safetensors(lora_file, {"lora_unet_test.lora_down.weight": torch.zeros(16, 32)})
    replay_dir = tmp_path / "lora" / "alice_proj" / "img" / "10_alice"
    _make_png(replay_dir / "orig_01.png", (1, 2, 3))

    targets = store.list_lora_targets()
    assert any(t["filename"] == "alice_person.safetensors" for t in targets)

    res_b = store.prepare_training_project({
        "mode": "continue",
        "target_lora_path": str(lora_file),
        "replay_cropped_dir": str(replay_dir),
    })
    assert res_b["summary"]["output_name"] == "alice_person_pref_v1"
    assert res_b["summary"]["has_replay"] is True
    assert res_b["recommended_overrides"]["unet_lr"] == 3e-5
    assert res_b["recommended_overrides"]["text_encoder_lr"] == 0.0
    assert res_b["recommended_overrides"]["lr_warmup_percent"] == 15.0
    assert res_b["recommended_overrides"]["ema_decay"] == 0.99
    assert 150 <= res_b["recommended_overrides"]["target_steps"] <= 400
    assert next_versioned_pref_name("alice_person", {"alice_person_pref_v1"}) == "alice_person_pref_v2"


def test_preferences_fastapi_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    _make_png(tmp_path / "plinth" / "gallery" / "api1.png", (99, 88, 77))
    from app.main import app

    client = TestClient(app)
    r = client.get("/api/preferences/ratings")
    assert r.status_code == 200
    assert r.json()["total"] == 0

    r = client.post("/api/preferences/rate", json={
        "image_ref": "/api/gallery/api1/image",
        "verdict": "up",
        "params": {"prompt": "cinematic portrait", "checkpoint": "RealTastic_Pro_V2.safetensors"},
    })
    assert r.status_code == 200
    assert r.json()["up"] == 1

    exp = client.get("/api/preferences/export")
    assert exp.status_code == 200
    assert exp.headers["content-type"] == "application/zip"

    clr = client.delete("/api/preferences/ratings")
    assert clr.status_code == 200
    assert clr.json()["total"] == 0

    imp = client.post("/api/preferences/import", files={"file": ("prefs.zip", exp.content, "application/zip")})
    assert imp.status_code == 200
    assert imp.json()["added"] == 1
    assert imp.json()["total_up"] == 1


# ---------------------------------------------------------------------------
# Part 2: Pooled-Only Live Steering Math, Thresholds, Hierarchy & PNG Info
# ---------------------------------------------------------------------------

def test_pooled_steering_exact_norm_preservation_and_ramp():
    p = [3.0, 4.0, 0.0, 0.0]  # norm = 5.0
    n = [0.0, 0.0, 6.0, 8.0]  # norm = 10.0
    d = [1.0, 0.0, 0.0, 0.0]

    p_out, n_out = apply_pooled_steering_vec(p, n, d, alpha=0.06)
    assert math.isclose(math.sqrt(sum(x * x for x in p_out)), 5.0, rel_tol=1e-6)
    assert math.isclose(math.sqrt(sum(x * x for x in n_out)), 10.0, rel_tol=1e-6)
    # Positive moves toward d; negative moves away from d
    assert p_out[0] > p[0]
    assert n_out[0] < n[0]

    # Torch tensor path matches exact norm preservation
    pt = torch.tensor([[3.0, 4.0, 0.0, 0.0]], dtype=torch.float32)
    nt = torch.tensor([[0.0, 0.0, 6.0, 8.0]], dtype=torch.float32)
    pt_out, nt_out = apply_pooled_steering_tensor(pt, nt, d, alpha=0.08)
    assert math.isclose(float(torch.linalg.vector_norm(pt_out).item()), 5.0, rel_tol=1e-5)
    assert math.isclose(float(torch.linalg.vector_norm(nt_out).item()), 10.0, rel_tol=1e-5)

    # Cold-start ramp & hard cap <= 0.12
    assert compute_effective_alpha(0.06, 4, 5) == 0.0
    assert math.isclose(compute_effective_alpha(0.06, 5, 5), 0.03, rel_tol=1e-6)
    assert math.isclose(compute_effective_alpha(0.06, 15, 15), 0.06, rel_tol=1e-6)
    assert math.isclose(compute_effective_alpha(0.50, 20, 20), MAX_STEERING_STRENGTH, rel_tol=1e-6)

    # Step-windowed cutoff (~65-70% of base steps)
    assert compute_steering_cutoff_step(28) == 18  # 19/28 = 67.9%
    assert compute_steering_cutoff_step(20) == 13  # 14/20 = 70.0%


def test_steering_thresholds_family_partition_hierarchy_and_caching():
    # Build ratings in pony and sdxl families
    ratings = []
    for i in range(5):
        ratings.append({
            "verdict": "up",
            "model_family": "pony",
            "params": {"prompt": f"warm sunlight portrait {i % 3}", "checkpoint": "RealTastic_Pro_V2.safetensors", "loras": [{"name": "faceA"}]},
            "timestamp": "2026-12-27T12:00:00Z",
        })
        ratings.append({
            "verdict": "down",
            "model_family": "pony",
            "params": {"prompt": f"harsh neon flash {i % 3}", "checkpoint": "RealTastic_Pro_V2.safetensors"},
            "timestamp": "2026-12-27T12:00:00Z",
        })
    # Add an SDXL rating that must NEVER leak into pony
    ratings.append({
        "verdict": "up",
        "model_family": "sdxl",
        "params": {"prompt": "sdxl only prompt", "checkpoint": "juggernautXL.safetensors"},
        "timestamp": "2026-12-27T12:00:00Z",
    })
    # Add another pony checkpoint rating; since active checkpoint already has 5 up & 5 down, cross-ckpt weight must drop to 0.0
    ratings.append({
        "verdict": "up",
        "model_family": "pony",
        "params": {"prompt": "other ckpt prompt", "checkpoint": "AutismMix_Pony.safetensors"},
        "timestamp": "2026-12-27T12:00:00Z",
    })

    weighted, meta = filter_and_weight_ratings(
        ratings,
        model_family="pony",
        active_checkpoint="RealTastic_Pro_V2.safetensors",
        active_loras=[{"name": "faceA"}],
    )
    assert meta["drop_cross_ckpt"] is True
    assert meta["scope"] == "checkpoint"
    assert len(weighted) == 10  # SDXL and other-checkpoint excluded!
    # Matching checkpoint + LoRA gets higher weight (1.5x) than matching checkpoint alone (1.0x)
    up_w = [w for r, w in weighted if r["verdict"] == "up"][0]
    down_w = [w for r, w in weighted if r["verdict"] == "down"][0]
    assert up_w > down_w * 1.4

    # Encoder call count should equal distinct prompt_hashes (6), not total ratings (10)
    calls = {"n": 0}
    def fake_enc(text: str):
        calls["n"] += 1
        return [1.0, 0.0, 0.0, 0.0] if "warm" in text else [0.0, 1.0, 0.0, 0.0]

    cache: dict[str, list[float]] = {}
    res = compute_steering_direction(
        ratings,
        fake_enc,
        model_family="pony",
        active_checkpoint="RealTastic_Pro_V2.safetensors",
        requested_strength=DEFAULT_STEERING_STRENGTH,
        pooled_cache=cache,
    )
    assert res["active"] is True
    assert calls["n"] == 6
    assert res["direction"][0] > 0.5 and res["direction"][1] < -0.5

    # Second call with same cache makes 0 encoder calls
    res2 = compute_steering_direction(
        ratings,
        fake_enc,
        model_family="pony",
        active_checkpoint="RealTastic_Pro_V2.safetensors",
        pooled_cache=cache,
    )
    assert calls["n"] == 6
    assert res2["steering_hash"] == res["steering_hash"]

    # Low norm -> clean no-op
    res_low = compute_steering_direction(
        ratings,
        lambda _t: [1.0, 0.0, 0.0, 0.0],
        model_family="pony",
        active_checkpoint="RealTastic_Pro_V2.safetensors",
    )
    assert res_low["active"] is False
    assert res_low["reason"] == "low_norm"

    # Below threshold in SDXL family -> clean no-op
    res_sdxl = compute_steering_direction(ratings, fake_enc, model_family="sdxl")
    assert res_sdxl["active"] is False
    assert res_sdxl["reason"] == "below_threshold"


def test_png_info_steering_round_trip():
    txt = build_a1111_parameters(
        prompt="portrait of a woman",
        negative_prompt="blurry",
        steps=24,
        sampler="Euler a",
        scheduler="Automatic",
        cfg_scale=4.5,
        seed=42,
        width=832,
        height=1152,
        steering_info={
            "active": True,
            "version": "v1",
            "alpha": 0.045,
            "scope": "checkpoint",
            "up_count": 10,
            "down_count": 8,
            "steering_hash": "abc123def0",
        },
    )
    parsed = parse_a1111_parameters(txt)
    assert parsed["improve_while_generating"] is True
    assert math.isclose(parsed["steering_strength"], 0.045, rel_tol=1e-4)
    assert parsed["steering_info"]["version"] == "v1"
    assert parsed["steering_info"]["scope"] == "checkpoint"
    assert parsed["steering_info"]["counts"] == "10up/8down"
    assert parsed["steering_info"]["hash"] == "abc123def0"


# ---------------------------------------------------------------------------
# Part 3: Hybrid Diffusion-DPO + SFT Anchor, Zero-VRAM Ref, Kohya Safetensors
# ---------------------------------------------------------------------------

def test_diffusion_dpo_loss_math_and_gradients():
    e_pol_w = torch.tensor(0.20, requires_grad=True)
    e_ref_w = torch.tensor(0.30)
    e_pol_l = torch.tensor(0.45, requires_grad=True)
    e_ref_l = torch.tensor(0.35)

    l_total, l_dpo, dw, dl = compute_diffusion_dpo_loss(e_pol_w, e_ref_w, e_pol_l, e_ref_l, beta=25.0, sft_anchor_weight=0.5)
    assert math.isclose(float(dw.item()), -0.10, abs_tol=1e-5)
    assert math.isclose(float(dl.item()), 0.10, abs_tol=1e-5)
    assert float(l_total.item()) > float(l_dpo.item())
    l_total.backward()
    # Gradient pushes e_pol_w DOWN (positive grad) and e_pol_l UP (negative grad)
    assert float(e_pol_w.grad.item()) > 0.0
    assert float(e_pol_l.grad.item()) < 0.0


def test_zero_vram_dpo_reference_and_kohya_safetensors_loader(tmp_path: Path):
    class FakeLoRA(nn.Module):
        def __init__(self, kname: str, ekey: str, rank: int = 8):
            super().__init__()
            self.kohya_name = kname
            self.export_key = ekey
            self.rank = rank
            self.alpha = float(rank)
            self.scale = 1.0
            self.lora_down = nn.Linear(16, rank, bias=False)
            self.lora_up = nn.Linear(rank, 16, bias=False)

    mod = FakeLoRA("lora_unet_down_blocks_0_to_q", "lora_unet_input_blocks_1_0_to_q", rank=8)
    # Save Kohya-key safetensors
    sf_path = tmp_path / "start.safetensors"
    w_down = torch.full((8, 16), 0.25, dtype=torch.float16)
    w_up = torch.full((16, 8), 0.50, dtype=torch.float16)
    save_kohya_lora_safetensors(
        sf_path,
        {
            "lora_unet_input_blocks_1_0_to_q.lora_down.weight": w_down,
            "lora_unet_input_blocks_1_0_to_q.lora_up.weight": w_up,
            "lora_unet_input_blocks_1_0_to_q.alpha": torch.tensor(4.0, dtype=torch.float32),
        },
        metadata={"ss_network_dim": "8"},
    )

    state, meta = load_kohya_lora_safetensors(sf_path)
    assert meta["ss_network_dim"] == "8"
    assert infer_lora_dim_alpha_from_state(state) == (8, 4)

    loaded, snapshot = load_starting_lora_into_modules([mod], state)
    assert loaded == 1
    assert mod.scale == 0.5  # alpha 4 / rank 8
    assert torch.allclose(mod.lora_down.weight.data, torch.full((8, 16), 0.25))

    # Mode (a) ZeroVramDpoReference: scale -> 0.0 inside, restored outside
    with ZeroVramDpoReference([mod], snapshot=None):
        assert mod.scale == 0.0
    assert mod.scale == 0.5

    # Mutate live policy weights, then Mode (b) ZeroVramDpoReference restores snapshot inside & live outside
    with torch.no_grad():
        mod.lora_down.weight.fill_(0.99)
    with ZeroVramDpoReference([mod], snapshot=snapshot):
        assert torch.allclose(mod.lora_down.weight.data, torch.full((8, 16), 0.25), atol=1e-2)
    assert torch.allclose(mod.lora_down.weight.data, torch.full((8, 16), 0.99), atol=1e-5)


def test_latent_cache_key_includes_manifest_hash_and_replay_mixing():
    k1 = compute_latent_cache_key(
        dataset_sha="abc", vae_fp="v1", target_w=832, target_h=1152,
        enable_bucket=True, bucket_no_upscale=True, max_bucket_area=0,
        enable_face_loss_mask=True, face_loss_weight=2.0, pref_manifest_hash="hash_a",
    )
    k2 = compute_latent_cache_key(
        dataset_sha="abc", vae_fp="v1", target_w=832, target_h=1152,
        enable_bucket=True, bucket_no_upscale=True, max_bucket_area=0,
        enable_face_loss_mask=True, face_loss_weight=2.0, pref_manifest_hash="hash_b",
    )
    assert k1 != k2

    sched = mix_replay_schedule(["p"] * 13, ["r"] * 5, replay_ratio=0.35, seed=7)
    r_frac = sched.count("r") / len(sched)
    assert 0.30 <= r_frac <= 0.40


def test_standing_generate_defaults_preserved_in_index_html():
    html = (Path(__file__).resolve().parent.parent / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="genTasteAccordion">' in html  # collapsed by default (no 'open')
    assert 'id="genImproveWhileGenerating"' in html
    assert 'id="genImproveWhileGenerating" checked' not in html  # default OFF
    assert 'id="genEnableHr" checked' in html or 'id="genEnableHr" aria-label="Hires Fix" checked' in html or 'checked' in html.split('id="genEnableHr"')[1][:80]
