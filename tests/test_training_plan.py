"""Unit tests for Dataset Guide, auto-scaling math, and Kohya TOML generation."""

from __future__ import annotations

from pathlib import Path

from app.services.gpu import get_memory_profile
from app.services.training_plan import (
    build_default_sample_prompts,
    calculate_training_plan,
    evaluate_dataset_readiness,
    generate_dataset_toml,
    generate_training_toml,
)


def test_dataset_readiness_tiers():
    assert evaluate_dataset_readiness("person", 0)["status"] == "empty"
    assert evaluate_dataset_readiness("person", 6)["status"] == "very_low"
    assert evaluate_dataset_readiness("person", 15)["status"] == "low"
    assert evaluate_dataset_readiness("person", 28)["status"] == "sweet_spot"
    assert evaluate_dataset_readiness("person", 60)["status"] == "large"


def test_auto_scaling_by_size_and_goal():
    gpu_24 = {"available": True, "vram_gb": 24.0, "memory_profile": get_memory_profile(24.0)}
    gpu_48 = {"available": True, "vram_gb": 48.0, "memory_profile": get_memory_profile(48.0)}

    proj_person = {"slug": "p1", "trigger_word": "ohwx woman", "model_family": "pony", "training_goal": "person", "target_width": 832, "target_height": 1152}
    tiny = calculate_training_plan(proj_person, 10, gpu_24)
    small = calculate_training_plan(proj_person, 15, gpu_24)
    medium = calculate_training_plan(proj_person, 28, gpu_24)
    large = calculate_training_plan(proj_person, 75, gpu_24)

    assert small["repeats"] >= medium["repeats"] >= large["repeats"]
    assert tiny["unet_lr"] < medium["unet_lr"]  # Gentler 0.85x LR limited to tiny sets (n < 12)
    assert small["unet_lr"] == medium["unet_lr"]
    assert 8 <= small["epochs"] <= 10
    assert "checkpoints to compare in Plinth Native" in medium["summary_text"]

    # High VRAM tier increases batch size to 2
    high_vram = calculate_training_plan(proj_person, 28, gpu_48)
    assert high_vram["batch_size"] == 2

    # Detail goal enables LoCon conv layers and lower LR
    proj_detail = {**proj_person, "training_goal": "detail"}
    detail_plan = calculate_training_plan(proj_detail, 40, gpu_24)
    assert detail_plan["use_locon"] is True
    assert detail_plan["conv_dim"] == 16
    assert detail_plan["unet_lr"] < medium["unet_lr"]


def test_toml_generation_with_and_without_vae(tmp_path: Path):
    gpu_24 = {"available": True, "vram_gb": 24.0, "memory_profile": get_memory_profile(24.0)}
    project_baked = {
        "slug": "elena",
        "trigger_word": "ohwx woman",
        "model_family": "pony",
        "training_goal": "person",
        "base_model_path": "/workspace/models/checkpoints/RealTastic_Pro_V2.safetensors",
        "vae_mode": "baked",
        "vae_path": "",
        "target_width": 832,
        "target_height": 1152,
    }
    plan = calculate_training_plan(project_baked, 28, gpu_24, mixed_orientations=True)
    ds_toml = generate_dataset_toml(project_baked, tmp_path / "img", plan)
    assert "resolution = [832, 1152]" in ds_toml
    assert "enable_bucket = true" in ds_toml

    tr_baked = generate_training_toml(
        project_baked, plan, tmp_path / "dataset.toml", tmp_path / "output", tmp_path / "sample_prompts.txt"
    )
    assert '\nvae =' not in tr_baked
    assert 'sample_sampler = "euler_a"' in tr_baked
    assert 'mixed_precision = "bf16"' in tr_baked
    assert "sdpa = true" in tr_baked

    project_ext_vae = {
        **project_baked,
        "vae_mode": "sdxl_fp16_fix",
        "vae_path": "/workspace/models/vae/sdxl_vae.safetensors",
    }
    tr_vae = generate_training_toml(
        project_ext_vae, plan, tmp_path / "dataset.toml", tmp_path / "output", tmp_path / "sample_prompts.txt"
    )
    assert 'vae = "/workspace/models/vae/sdxl_vae.safetensors"' in tr_vae


def test_default_sample_prompts():
    prompts = build_default_sample_prompts("ohwx woman", "pony", "person", "", 832, 1152)
    assert len(prompts) == 3  # 3 varied default Person preview prompts
    assert all("ohwx woman" in p and "--s 24 --l 4.5" in p and ("--w 832 --h 1152" in p or "--w 1152 --h 832" in p) for p in prompts)


def test_person_preset_and_four_vram_tiers():
    proj = {
        "slug": "tier-test",
        "trigger_word": "ohwx",
        "model_family": "pony",
        "training_goal": "person",
        "target_width": 832,
        "target_height": 1152,
    }
    cases = [
        (48.0, "high_vram", 2, 1, "adamw_fused", False, 4, "fp32", 0, 1e-5, 1e-4, 0.5),
        (24.0, "standard_24gb", 1, 2, "adamw8bit", True, 4, "fp32", 0, 1e-5, 1e-4, 0.5),
        (16.0, "mid_16gb", 1, 2, "adamw8bit", True, 2, "bf16", 1024 * 1024, 1e-5, 1e-4, 0.5),
        (12.0, "low_12gb_or_dev", 1, 2, "adafactor", True, 2, "bf16", 1024 * 1024, 0.0, 1.2e-4, 0.0),
    ]
    for vram, tier, bs, ga, opt, gc, vae_bs, pvae, mba, te_lr, unet_lr, freeze in cases:
        gpu = {"available": True, "vram_gb": vram, "memory_profile": get_memory_profile(vram)}
        plan = calculate_training_plan(proj, 18, gpu)
        assert plan["vram_tier"] == tier
        assert plan["batch_size"] == bs
        assert plan["grad_accum_steps"] == ga
        assert plan["effective_batch_size"] == 2
        assert plan["optimizer_type"] == opt
        assert plan["gradient_checkpointing"] is gc
        assert plan["vae_encode_batch"] == vae_bs
        assert plan["preview_vae_dtype"] == pvae
        assert plan["max_bucket_area"] == mba
        assert plan["text_encoder_lr"] == te_lr
        assert plan["unet_lr"] == unet_lr
        assert plan["te_freeze_ratio"] == freeze
        assert plan["loss_type"] == "huber"
        assert plan["noise_offset"] == 0.0
        assert plan["shuffle_tags"] is True
        assert plan["caption_tag_dropout_rate"] == 0.0
        assert plan["total_steps"] == 1800
