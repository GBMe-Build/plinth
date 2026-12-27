"""Regression & unit tests for Section 3: LoRA Training — Match & Exceed Kohya."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")
nn = torch.nn

from app.services import native_train_worker as ntw  # noqa: E402
from app.services import train_helpers as th  # noqa: E402
from app.services.gpu import get_memory_profile  # noqa: E402
from app.services.native_trainer import NativeTrainingRunner  # noqa: E402
from app.services.training_plan import calculate_training_plan, generate_dataset_toml  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_SRC = Path(ntw.__file__).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Always-on Bucketing, bucket_no_upscale, and Kohya SDXL add_time_ids
# ---------------------------------------------------------------------------


def test_always_on_bucket_and_bucket_no_upscale_defaults() -> None:
    gpu = {"vram_gb": 48.0, "memory_profile": get_memory_profile(48.0)}
    for goal in ("person", "detail", "style", "pose"):
        plan = calculate_training_plan(
            {"training_goal": goal, "model_family": "pony", "trigger_word": "ohwx woman"},
            image_count=25,
            gpu_info=gpu,
            mixed_orientations=False,
        )
        assert plan["enable_bucket"] is True
        assert plan["bucket_no_upscale"] is True
        toml = generate_dataset_toml({"slug": "demo"}, Path("/tmp/sub"), plan)
        assert "enable_bucket = true" in toml
        assert "bucket_no_upscale = true" in toml


def test_person_preset_section3_defaults() -> None:
    gpu = {"vram_gb": 48.0, "memory_profile": get_memory_profile(48.0)}
    plan = calculate_training_plan(
        {"training_goal": "person", "model_family": "pony", "trigger_word": "ohwx woman"},
        image_count=24,
        gpu_info=gpu,
    )
    assert plan["loss_type"] == "huber"
    assert plan["huber_schedule"] == "snr"
    assert plan["ip_noise_gamma"] == pytest.approx(0.05)
    assert plan["flip_aug"] is False
    assert plan["network_dropout"] == 0.0
    assert plan["enable_face_loss_mask"] is True
    assert plan["face_loss_weight"] == pytest.approx(2.25)
    assert plan["ema_decay"] == pytest.approx(0.995)


def test_compute_bucket_size_no_upscale() -> None:
    # Small 512x768 portrait must NOT be upscaled to 832x1152 when bucket_no_upscale=True
    bw, bh = ntw.compute_bucket_size(512, 768, 832, 1152, enable_bucket=True, bucket_no_upscale=True)
    assert bw <= 512 and bh <= 768
    assert bw == 512 and bh == 768

    # Large 1600x2400 portrait is cleanly downscaled to ~832x1152 area
    bw_lg, bh_lg = ntw.compute_bucket_size(1600, 2400, 832, 1152, enable_bucket=True, bucket_no_upscale=True)
    assert bw_lg % 64 == 0 and bh_lg % 64 == 0
    assert bw_lg < 1600 and bh_lg < 2400

    # With bucket_no_upscale=False, small 512x768 scales up toward target area
    bw_up, bh_up = ntw.compute_bucket_size(512, 768, 832, 1152, enable_bucket=True, bucket_no_upscale=False)
    assert bw_up * bh_up > 512 * 768


def test_kohya_sdxl_time_ids_use_preresize_orig_dims_and_bucket_crop() -> None:
    tids = th.compute_sdxl_time_ids(orig_h=2400, orig_w=1600, crop_top=32, crop_left=0, bucket_h=1152, bucket_w=832)
    assert tids == [2400, 1600, 32, 0, 1152, 832]
    # Worker must pass (oh, ow) pre-resize dimensions into compute_sdxl_time_ids, not (rh, rw)
    assert "compute_sdxl_time_ids(oh_, ow_, top, left, bh_, bw_)" in WORKER_SRC


# ---------------------------------------------------------------------------
# 2. CLIP Pad-Token Batch Padding, Multi-Chunk BOS/EOS Stripping, 20 Variants
# ---------------------------------------------------------------------------


def test_strip_inner_chunk_bos_eos_kohya_layout() -> None:
    c1 = torch.arange(77 * 4, dtype=torch.float32).view(1, 77, 4)
    c2 = torch.arange(77 * 4, dtype=torch.float32).view(1, 77, 4) + 1000.0
    c3 = torch.arange(77 * 4, dtype=torch.float32).view(1, 77, 4) + 2000.0

    out1 = th.strip_inner_chunk_bos_eos([c1])
    assert out1.shape == (1, 77, 4)
    assert torch.equal(out1, c1)

    out2 = th.strip_inner_chunk_bos_eos([c1, c2])
    assert out2.shape == (1, 152, 4)  # 1 BOS + 75 + 75 + 1 EOS
    assert torch.equal(out2[:, 0, :], c1[:, 0, :])  # leading BOS from chunk 0
    assert torch.equal(out2[:, 1:76, :], c1[:, 1:76, :])  # 75 tokens from chunk 0
    assert torch.equal(out2[:, 76:151, :], c2[:, 1:76, :])  # 75 tokens from chunk 1 (no inner EOS/BOS)
    assert torch.equal(out2[:, 151, :], c2[:, 76, :])  # trailing EOS from last chunk

    out3 = th.strip_inner_chunk_bos_eos([c1, c2, c3])
    assert out3.shape == (1, 227, 4)  # 1 BOS + 225 + 1 EOS


def test_pad_prompt_embeds_batch_uses_true_pad_hidden_states_not_zeros() -> None:
    dim = 16
    short_seq = torch.ones((77, dim), dtype=torch.float32) * 2.0
    long_seq = torch.ones((152, dim), dtype=torch.float32) * 3.0
    # Non-zero concatenated [CLIP-L(eos_pad), CLIP-G(0_pad)] hidden state
    pad_vec = torch.linspace(0.25, 1.75, dim, dtype=torch.float32)

    batch = th.pad_prompt_embeds_batch([short_seq, long_seq], pad_vec)
    assert batch.shape == (2, 152, dim)
    assert torch.allclose(batch[0, :77], short_seq)
    # Padded tail must equal true CLIP pad-token hidden state, never all-zero
    assert torch.allclose(batch[0, 77:], pad_vec.unsqueeze(0).expand(75, -1))
    assert float(batch[0, 77:].abs().sum().item()) > 0.0
    assert torch.allclose(batch[1], long_seq)


def test_expanded_post_freeze_caption_variants_and_no_zero_fpad() -> None:
    assert th.DEFAULT_CACHED_CAPTION_VARIANTS >= 16
    assert th.DEFAULT_CACHED_CAPTION_VARIANTS <= 24
    assert "F.pad(t, (0, 0, 0, max_seq - t.shape[0]))" not in WORKER_SRC
    assert "pad_prompt_embeds_batch(pe_list" in WORKER_SRC
    assert "DEFAULT_CACHED_CAPTION_VARIANTS" in WORKER_SRC


# ---------------------------------------------------------------------------
# 3. SNR-Scheduled Pseudo-Huber Loss + ip_noise_gamma
# ---------------------------------------------------------------------------


def test_snr_scheduled_pseudo_huber_loss_distinct_per_timestep() -> None:
    # Typical DDPM linear beta schedule alphas_cumprod decreasing from ~0.999 to ~0.004
    betas = torch.linspace(0.00085, 0.012, 1000, dtype=torch.float32)
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
    timesteps = torch.tensor([10, 500, 990], dtype=torch.long)

    c_vals = th.compute_huber_c_for_timesteps(0.1, "snr", alphas_cumprod, timesteps)
    assert c_vals.shape == (3,)
    # Low noise (t=10, high SNR) -> smallest c; high noise (t=990, low SNR) -> largest c (~0.1)
    assert c_vals[0] < c_vals[1] < c_vals[2]
    assert float(c_vals[2].item()) == pytest.approx(0.1, rel=0.05)

    pred = torch.ones((3, 4, 8, 8), dtype=torch.float32) * 0.5
    target = torch.zeros((3, 4, 8, 8), dtype=torch.float32)
    loss = th.compute_pseudo_huber_loss(pred, target, huber_c=0.1, huber_schedule="snr", alphas_cumprod=alphas_cumprod, timesteps=timesteps)
    assert loss.shape == pred.shape
    # Verify exact pseudo-Huber formula sqrt(diff^2 + c^2) - c for each sample
    for i in range(3):
        ci = float(c_vals[i].item())
        expected = math.sqrt(0.25 + ci * ci) - ci
        assert float(loss[i].mean().item()) == pytest.approx(expected, rel=1e-5)


def test_ip_noise_gamma_perturbs_input_without_touching_clean_noise() -> None:
    g1 = torch.Generator().manual_seed(123)
    latents = torch.randn((2, 4, 8, 8), generator=g1)
    noise = torch.randn((2, 4, 8, 8), generator=g1)
    noise_copy = noise.clone()
    sqrt_a = torch.full((2, 1, 1, 1), 0.7)
    sqrt_1ma = torch.full((2, 1, 1, 1), 0.714)

    clean_noisy = th.add_ip_noise_gamma(latents, noise, sqrt_a, sqrt_1ma, ip_noise_gamma=0.0)
    assert torch.allclose(clean_noisy, sqrt_a * latents + sqrt_1ma * noise)

    g2 = torch.Generator().manual_seed(456)
    perturbed = th.add_ip_noise_gamma(latents, noise, sqrt_a, sqrt_1ma, ip_noise_gamma=0.05, generator=g2)
    assert not torch.allclose(perturbed, clean_noisy)
    assert torch.equal(noise, noise_copy)  # target noise stays untouched


# ---------------------------------------------------------------------------
# 4. Normalized Face-Weighted Loss Masking
# ---------------------------------------------------------------------------


def test_face_loss_mask_normalized_and_weighted_with_and_without_face() -> None:
    # No face detected -> uniform 1.0 weight map
    uniform = th.build_face_loss_mask(144, 104, face_boxes=[], img_w=832, img_h=1152, face_weight=2.25)
    assert uniform.shape == (1, 144, 104)
    assert torch.allclose(uniform, torch.ones_like(uniform))

    # Full-body shot with small face box vs close-up shot with large face box
    full_body = th.build_face_loss_mask(144, 104, face_boxes=[(320, 120, 512, 320)], img_w=832, img_h=1152, face_weight=2.25)
    close_up = th.build_face_loss_mask(144, 104, face_boxes=[(150, 100, 680, 760)], img_w=832, img_h=1152, face_weight=2.25)

    assert full_body.shape == (1, 144, 104)
    assert float(full_body.mean().item()) == pytest.approx(1.0, abs=1e-4)
    assert float(close_up.mean().item()) == pytest.approx(1.0, abs=1e-4)

    # Face center should be ~2.25x background corner
    bg_val = float(full_body[0, -1, -1].item())
    face_peak = float(full_body[0, 27, 52].item())
    assert face_peak / bg_val == pytest.approx(2.25, rel=0.08)


# ---------------------------------------------------------------------------
# 5. Weight EMA Warmup, Non-Mutating Export, and Resume Round-Trip + TE Freeze
# ---------------------------------------------------------------------------


def test_lora_weight_ema_warmup_export_and_resume_with_te_freeze(tmp_path: Path) -> None:
    unet_p = nn.Parameter(torch.zeros(4, 4))
    te_p = nn.Parameter(torch.zeros(3, 3))
    named = {"unet.down": unet_p, "te.down": te_p}
    ema = th.LoRAWeightEMA(named, decay=0.995)

    # Step 1 warmup decay: (1 + 1) / (10 + 1) = 2/11 < 0.995
    unet_p.data.fill_(1.0)
    te_p.data.fill_(1.0)
    ema.update(named)
    assert ema.step == 1
    assert ema.effective_decay() == pytest.approx(2.0 / 11.0, rel=1e-5)
    expected_val = (1.0 - 2.0 / 11.0) * 1.0
    assert torch.allclose(ema.export_weight("unet.down", unet_p), torch.full_like(unet_p, expected_val))
    # Raw trainable weight must remain untouched at 1.0
    assert torch.allclose(unet_p.data, torch.ones_like(unet_p))

    # Freeze TE (preserving d94081d clear_frozen_te_grads fix)
    te_snapshot = ema.export_weight("te.down", te_p).clone()
    te_p.requires_grad_(False)
    ntw.clear_frozen_te_grads([te_p])
    unet_p.data.fill_(2.0)
    te_p.data.fill_(99.0)
    ema.update(named)
    # Frozen TE EMA shadow must NOT move; UNet EMA shadow moves toward 2.0
    assert torch.allclose(ema.export_weight("te.down", te_p), te_snapshot)
    assert float(ema.export_weight("unet.down", unet_p).mean().item()) > expected_val

    # Save & reload resume state round-trip
    state_file = tmp_path / "resume_state.pt"
    torch.save({"ema": ema.state_dict()}, state_file)
    loaded = torch.load(state_file, map_location="cpu", weights_only=False)
    ema2 = th.LoRAWeightEMA({"unet.down": nn.Parameter(torch.zeros(4, 4)), "te.down": nn.Parameter(torch.zeros(3, 3))}, decay=0.995)
    ema2.load_state_dict(loaded["ema"])
    assert ema2.step == ema.step
    assert torch.allclose(ema2.export_weight("unet.down", unet_p), ema.export_weight("unet.down", unet_p))
    assert torch.allclose(ema2.export_weight("te.down", te_p), te_snapshot)


# ---------------------------------------------------------------------------
# 6. Auto Best-Epoch Face Similarity Scoring & Status/UI Wiring
# ---------------------------------------------------------------------------


def _make_portrait(bg_rgb: tuple[int, int, int], face_rgb: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (128, 128), bg_rgb)
    draw = ImageDraw.Draw(img)
    draw.ellipse((32, 20, 96, 92), fill=face_rgb)
    draw.ellipse((46, 46, 56, 54), fill=(30, 30, 30))
    draw.ellipse((72, 46, 82, 54), fill=(30, 30, 30))
    draw.rectangle((54, 70, 74, 75), fill=(160, 70, 70))
    return img


def test_face_similarity_scorer_and_best_epoch_selection() -> None:
    ref = _make_portrait((210, 210, 220), (235, 195, 165))
    close_match = _make_portrait((205, 205, 215), (232, 192, 162))
    poor_match = _make_portrait((20, 20, 20), (60, 140, 210))

    scorer = th.FaceSimilarityScorer()
    assert scorer.fit_reference_images([ref]) == 1
    s_good = scorer.score_previews([close_match])
    s_bad = scorer.score_previews([poor_match])
    assert s_good is not None and s_bad is not None
    assert s_good > s_bad

    # Tie breaks toward earlier epoch to avoid overcooking
    assert th.select_recommended_best_epoch({1: 0.70, 2: 0.85, 3: 0.85, 4: 0.81}) == 2
    assert th.select_recommended_best_epoch({}) is None


def test_native_trainer_epoch_scored_event_and_ui_highlight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True)
    (out_dir / "demo-000001.safetensors").write_bytes(b"1" * 1024)
    (out_dir / "demo-000002.safetensors").write_bytes(b"2" * 1024)
    (out_dir / "demo.safetensors").write_bytes(b"3" * 1024)
    (out_dir / "epoch_scores.json").write_text(
        json.dumps(
            {
                "total_epochs": 3,
                "epoch_scores": {"1": 0.71, "2": 0.89, "3": 0.84},
                "epoch_filenames": {"1": "demo-000001.safetensors", "2": "demo-000002.safetensors", "3": "demo.safetensors"},
                "recommended_best_epoch": 2,
            }
        ),
        encoding="utf-8",
    )

    from app.services import native_trainer as nt_mod

    monkeypatch.setattr(nt_mod.project_store, "load_project", lambda slug: {"slug": slug, "trigger_word": "ohwx", "model_family": "pony"})
    monkeypatch.setattr(nt_mod.project_store, "ensure_project_dirs", lambda slug: {"output": out_dir})
    monkeypatch.setattr(nt_mod, "sync_epochs_to_forge", lambda slug, od: [
        {"filename": "demo-000001.safetensors", "size_mb": 0.1},
        {"filename": "demo-000002.safetensors", "size_mb": 0.1},
        {"filename": "demo.safetensors", "size_mb": 0.1},
    ])
    monkeypatch.setattr(nt_mod, "list_sample_images", lambda od: [])

    runner = NativeTrainingRunner()
    status = runner.get_status("demo")
    assert status["recommended_best_epoch"] == 2
    by_name = {e["filename"]: e for e in status["epochs"]}
    assert by_name["demo-000001.safetensors"]["is_recommended_best"] is False
    assert by_name["demo-000002.safetensors"]["is_recommended_best"] is True
    assert by_name["demo-000002.safetensors"]["face_similarity"] == pytest.approx(0.89)
    assert by_name["demo.safetensors"]["epoch_number"] == 3
    assert by_name["demo.safetensors"]["is_recommended_best"] is False

    # Verify UI renders the best-epoch badge and CSS class
    app_js = (REPO_ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
    styles_css = (REPO_ROOT / "app" / "static" / "styles.css").read_text(encoding="utf-8")
    assert "is_recommended_best" in app_js
    assert "epoch-best-badge" in app_js
    assert ".epoch-row.epoch-row-best" in styles_css


# ---------------------------------------------------------------------------
# 7. Full Kohya ss_* & SAI modelspec.* Safetensors Metadata
# ---------------------------------------------------------------------------


def test_full_kohya_and_modelspec_safetensors_metadata() -> None:
    meta = th.build_lora_safetensors_metadata(
        slug="holly_v1",
        network_dim=32,
        network_alpha=16,
        unet_lr=1e-4,
        text_encoder_lr=1e-5,
        min_snr_gamma=5.0,
        huber_schedule="snr",
        huber_c=0.1,
        ip_noise_gamma=0.05,
        captions=["ohwx woman, smiling, studio light", "ohwx woman, outdoor portrait"],
        repeats=8,
        target_w=832,
        target_h=1152,
        enable_bucket=True,
        bucket_no_upscale=True,
        clip_skip=2,
        epoch_num=5,
        num_epochs=10,
        step_num=900,
        lr_scheduler="cosine",
        optimizer_name="adamw_fused",
        noise_offset=0.0,
        flip_aug=False,
        network_dropout=0.0,
        base_model_name="ponyDiffusionV6XL.safetensors",
        prediction_type="epsilon",
        dataset_sha="abc123",
        training_goal="person",
        ema_decay=0.995,
        face_loss_weight=2.25,
    )
    required_keys = [
        "ss_unet_lr", "ss_text_encoder_lr", "ss_min_snr_gamma", "ss_huber_schedule",
        "ss_huber_c", "ss_ip_noise_gamma", "ss_tag_frequency", "ss_network_module",
        "ss_network_dim", "ss_network_alpha", "ss_resolution", "ss_enable_bucket",
        "ss_bucket_no_upscale", "ss_clip_skip", "ss_epoch", "ss_num_epochs",
        "ss_lr_scheduler", "ss_optimizer", "ss_noise_offset", "ss_flip_aug",
        "ss_network_dropout", "ss_sd_model_name", "ss_base_model_version",
        "modelspec.sai_model_spec", "modelspec.architecture", "modelspec.implementation",
        "modelspec.title", "modelspec.resolution", "modelspec.prediction_type", "modelspec.date",
    ]
    for key in required_keys:
        assert key in meta, f"Missing metadata key: {key}"
        assert isinstance(meta[key], str), f"Metadata value for {key} must be str"

    parsed_freq = json.loads(meta["ss_tag_frequency"])
    assert "8_holly_v1" in parsed_freq
    assert parsed_freq["8_holly_v1"]["ohwx woman"] == 16
    assert parsed_freq["8_holly_v1"]["smiling"] == 8
    assert meta["modelspec.sai_model_spec"] == "1.0.0"
    assert meta["modelspec.resolution"] == "832x1152"
    assert meta["modelspec.prediction_type"] == "epsilon"


# ---------------------------------------------------------------------------
# 8. 4-Tier VRAM Adaptation Preserved
# ---------------------------------------------------------------------------


def test_four_tier_vram_adaptation_intact() -> None:
    for vram, expected_tier in [(48.0, "high_vram"), (24.0, "standard_24gb"), (16.0, "mid_16gb"), (12.0, "low_12gb_or_dev")]:
        gpu = {"vram_gb": vram, "memory_profile": get_memory_profile(vram)}
        plan = calculate_training_plan(
            {"training_goal": "person", "model_family": "pony", "trigger_word": "ohwx"},
            image_count=20,
            gpu_info=gpu,
        )
        assert plan["vram_tier"] == expected_tier
        assert plan["enable_bucket"] is True
        assert plan["bucket_no_upscale"] is True
