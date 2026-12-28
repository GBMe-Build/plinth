"""Tests for Phase 1 Model-Agnostic Refactor, Style/Detail Preset Upgrades, and Public Repo Cleanup."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from app.services.captions import assemble_caption
from app.services.hf_browser import infer_base_badge
from app.services.joycaption_worker import parse_tags_and_rating, tags_prompt_for_family
from app.services.model_manager import ModelManager
from app.services.native_worker import _detect_checkpoint_arch, _resolve_generation_clip_skip
from app.services.preference_steering import (
    evaluate_steering_readiness,
    filter_and_weight_ratings,
    infer_model_family,
)
from app.services.preferences import PreferenceStore
from app.services.safetensors_io import detect_model_family, inspect_safetensors, resolve_clip_skip
from app.services.training_plan import (
    build_default_sample_prompts,
    calculate_training_plan,
    is_pony_checkpoint,
    upgrade_legacy_sample_prompts,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_fake_safetensors(
    path: Path,
    tensors: dict[str, list[int]],
    metadata: dict[str, str] | None = None,
) -> Path:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    for name, shape in tensors.items():
        n_elems = 1
        for d in shape:
            n_elems *= d
        n_bytes = n_elems * 2  # F16
        header[name] = {
            "dtype": "F16",
            "shape": shape,
            "data_offsets": [offset, offset + n_bytes],
        }
        offset += n_bytes
    header_bytes = json.dumps(header).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + (b"\x00" * offset)
    path.write_bytes(payload)
    return path


def _sdxl_tensors() -> dict[str, list[int]]:
    return {
        "conditioner.embedders.1.model.ln_final.weight": [1280],
        "model.diffusion_model.label_emb.0.0.weight": [1280, 2816],
    }


def _sd15_tensors() -> dict[str, list[int]]:
    return {
        "cond_stage_model.transformer.text_model.final_layer_norm.weight": [768],
        "model.diffusion_model.input_blocks.0.0.weight": [320, 4, 3, 3],
    }


def _flux_tensors() -> dict[str, list[int]]:
    return {
        "double_blocks.0.img_attn.qkv.weight": [64, 64],
        "single_blocks.0.linear1.weight": [64, 64],
    }


def _sd3_tensors() -> dict[str, list[int]]:
    return {
        "model.diffusion_model.joint_blocks.0.context_block.attn.qkv.weight": [64, 64],
    }


def _unknown_tensors() -> dict[str, list[int]]:
    return {
        "weird_custom_layer.weight": [16, 16],
    }


# ---------------------------------------------------------------------------
# 1. Unified detect_model_family() priority order
# ---------------------------------------------------------------------------

def test_detect_model_family_priority_order(tmp_path: Path) -> None:
    # Header: SDXL + metadata says Illustrious + filename says pony
    # Priority: override > header > metadata > filename > default 'sdxl'
    ckpt = _write_fake_safetensors(
        tmp_path / "pony_misleading_name.safetensors",
        _sdxl_tensors(),
        metadata={"modelspec.title": "NoobAI Illustrious XL v1.0"},
    )

    # 1. Explicit manual override wins over everything
    det_override = detect_model_family(path=ckpt, manual_override="pony")
    assert det_override["family"] == "pony"
    assert det_override["source"] == "override"
    assert det_override["is_sdxl_compatible"] is True

    # 2. Metadata beats filename for SDXL subfamily when override is auto/None
    det_meta = detect_model_family(path=ckpt, manual_override="auto")
    assert det_meta["family"] == "illustrious"
    assert det_meta["source"] == "metadata"
    assert det_meta["is_sdxl_compatible"] is True

    # 3. Filename heuristics apply when SDXL metadata has no subfamily
    ckpt_fname = _write_fake_safetensors(
        tmp_path / "cyberrealistic_pony_v7.safetensors",
        _sdxl_tensors(),
        metadata={"modelspec.architecture": "stable-diffusion-xl-v1-base"},
    )
    det_fname = detect_model_family(path=ckpt_fname)
    assert det_fname["family"] == "pony"
    assert det_fname["source"] == "filename"

    # 4. Unknown SDXL checkpoint defaults to 'sdxl' (NEVER 'pony')
    ckpt_plain = _write_fake_safetensors(
        tmp_path / "my_custom_model.safetensors",
        _sdxl_tensors(),
    )
    det_plain = detect_model_family(path=ckpt_plain)
    assert det_plain["family"] == "sdxl"
    assert det_plain["architecture"] == "sdxl"
    assert det_plain["is_sdxl_compatible"] is True

    # 5. Tensor-key architecture (Flux / SD3 / SD1.5 / unknown) beats filename
    flux_ckpt = _write_fake_safetensors(tmp_path / "pony_named_flux.safetensors", _flux_tensors())
    det_flux = detect_model_family(path=flux_ckpt)
    assert det_flux["family"] == "flux_dit"
    assert det_flux["source"] == "header"
    assert det_flux["is_sdxl_compatible"] is False

    sd3_ckpt = _write_fake_safetensors(tmp_path / "sdxl_named_sd3.safetensors", _sd3_tensors())
    det_sd3 = detect_model_family(path=sd3_ckpt)
    assert det_sd3["family"] == "sd3"
    assert det_sd3["is_sdxl_compatible"] is False

    unk_ckpt = _write_fake_safetensors(tmp_path / "unknown_model.safetensors", _unknown_tensors())
    det_unk = detect_model_family(path=unk_ckpt)
    assert det_unk["family"] == "unknown"
    assert det_unk["is_sdxl_compatible"] is False


def test_prompt_text_never_overrides_checkpoint_family() -> None:
    # Even with Pony score tags in the prompt, an SDXL checkpoint stays 'sdxl'
    assert infer_model_family("juggernaut_xl_v9.safetensors", "score_9, score_8_up, source_pony") == "sdxl"
    assert infer_model_family("noobai_v1.safetensors", "score_9, source_pony") == "illustrious"
    assert infer_model_family("autismmix_pony.safetensors", "a normal photograph") == "pony"
    assert is_pony_checkpoint("", "juggernaut_xl.safetensors") is False
    assert is_pony_checkpoint("", "RealTastic_Pro_V2.safetensors") is True
    assert infer_base_badge("org/noobai-xl", [], {}, "checkpoints", []) == "Illustrious"
    assert infer_base_badge("org/juggernaut-xl", [], {}, "checkpoints", []) == "SDXL"


# ---------------------------------------------------------------------------
# 2. Non-SDXL guard & clip_skip resolution
# ---------------------------------------------------------------------------

def test_non_sdxl_guard_rejects_unsupported_architectures(tmp_path: Path) -> None:
    sdxl_ckpt = _write_fake_safetensors(tmp_path / "base_sdxl.safetensors", _sdxl_tensors())
    sd15_ckpt = _write_fake_safetensors(tmp_path / "v15.safetensors", _sd15_tensors())
    flux_ckpt = _write_fake_safetensors(tmp_path / "flux_dev.safetensors", _flux_tensors())
    sd3_ckpt = _write_fake_safetensors(tmp_path / "sd35_large.safetensors", _sd3_tensors())
    unk_ckpt = _write_fake_safetensors(tmp_path / "mystery.safetensors", _unknown_tensors())

    assert _detect_checkpoint_arch(str(sdxl_ckpt)) == "sdxl"
    assert _detect_checkpoint_arch(str(sd15_ckpt)) == "sd15"

    for bad_ckpt, expected_token in (
        (flux_ckpt, "flux_dit"),
        (sd3_ckpt, "sd3"),
        (unk_ckpt, "unknown"),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            _detect_checkpoint_arch(str(bad_ckpt))
        assert expected_token in str(exc_info.value).lower()
        assert "unsupported" in str(exc_info.value).lower()


def test_clip_skip_auto_resolution(tmp_path: Path) -> None:
    sdxl_ckpt = _write_fake_safetensors(tmp_path / "juggernaut_xl.safetensors", _sdxl_tensors())
    pony_ckpt = _write_fake_safetensors(tmp_path / "pony_diffusion_v6.safetensors", _sdxl_tensors())
    il_ckpt = _write_fake_safetensors(
        tmp_path / "anime_model.safetensors",
        _sdxl_tensors(),
        metadata={"modelspec.title": "Illustrious XL v1.0"},
    )

    assert resolve_clip_skip("auto", checkpoint_path=sdxl_ckpt) == 1
    assert resolve_clip_skip("auto", checkpoint_path=pony_ckpt) == 2
    assert resolve_clip_skip("auto", checkpoint_path=il_ckpt) == 2
    assert _resolve_generation_clip_skip({"clip_skip": "auto"}, str(sdxl_ckpt)) == 1
    assert _resolve_generation_clip_skip({"clip_skip": "auto"}, str(pony_ckpt)) == 2
    assert _resolve_generation_clip_skip({"clip_skip": "auto"}, str(il_ckpt)) == 2
    # Explicit overrides preserved
    assert _resolve_generation_clip_skip({"clip_skip": 2}, str(sdxl_ckpt)) == 2
    assert _resolve_generation_clip_skip({"clip_skip": 1}, str(pony_ckpt)) == 1


def test_training_worker_uniform_hidden_states_no_clip_skip_split() -> None:
    src = (REPO_ROOT / "app" / "services" / "native_train_worker.py").read_text(encoding="utf-8")
    assert 'clip_skip = 2 if model_family in ("pony", "illustrious") else 1' not in src
    assert "cs={clip_skip}" not in src
    assert "hidden = out.hidden_states[-2]" in src
    assert "is_sdxl_compatible" in src


# ---------------------------------------------------------------------------
# 3. Style & Detail Preset Upgrades across all 3 families (sdxl, pony, illustrious)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["sdxl", "pony", "illustrious"])
def test_style_preset_upgrades_all_families(family: str) -> None:
    gpu_info = {"vram_gb": 48.0}
    plan = calculate_training_plan(
        project={"training_goal": "style", "model_family": family, "trigger_word": "ohwx style"},
        image_count=30,  # medium tier, lr_scale = 1.0
        gpu_info=gpu_info,
    )
    assert plan["model_family"] == family
    assert plan["loss_type"] == "huber"
    assert plan["huber_schedule"] == "snr"
    assert plan["noise_offset"] == 0.0
    assert plan["shuffle_tags"] is True
    assert plan["ip_noise_gamma"] == 0.05
    if family == "sdxl":
        assert plan["text_encoder_lr"] == pytest.approx(5e-6)
        assert plan["te_freeze_ratio"] == pytest.approx(0.4)
    else:
        assert plan["text_encoder_lr"] == pytest.approx(1e-5)
        assert plan["te_freeze_ratio"] == pytest.approx(0.5)


@pytest.mark.parametrize("family", ["sdxl", "pony", "illustrious"])
def test_detail_preset_upgrades_all_families(family: str) -> None:
    gpu_info = {"vram_gb": 48.0}
    plan = calculate_training_plan(
        project={"training_goal": "detail", "model_family": family, "trigger_word": "ohwx detail"},
        image_count=30,  # medium tier, lr_scale = 1.0
        gpu_info=gpu_info,
    )
    assert plan["model_family"] == family
    assert plan["network_dim"] == 32
    assert plan["network_alpha"] == 16
    assert plan["use_locon"] is True
    assert plan["conv_dim"] == 16
    assert plan["conv_alpha"] == 8
    assert plan["unet_lr"] == pytest.approx(7e-5)
    assert plan["text_encoder_lr"] == pytest.approx(5e-6)
    assert plan["te_freeze_ratio"] == pytest.approx(0.1)
    assert plan["loss_type"] == "huber"
    assert plan["huber_schedule"] == "snr"
    assert plan["noise_offset"] == 0.0
    assert plan["shuffle_tags"] is True
    assert plan["ip_noise_gamma"] == 0.05


# ---------------------------------------------------------------------------
# 4. Family-adaptive sample prompts & safe legacy upgrade
# ---------------------------------------------------------------------------

def test_family_adaptive_sample_prompts() -> None:
    pony_prompts = build_default_sample_prompts("ohwx woman", model_family="pony", training_goal="person")
    assert len(pony_prompts) == 3
    assert "score_9, score_8_up, score_7_up" in pony_prompts[0]
    assert "--l 4.5" in pony_prompts[0]

    sdxl_prompts = build_default_sample_prompts("ohwx woman", model_family="sdxl", training_goal="person")
    assert len(sdxl_prompts) == 3
    assert "score_9" not in sdxl_prompts[0]
    assert "--l 6.0" in sdxl_prompts[0]
    assert "--n blurry, low quality" in sdxl_prompts[0]

    il_prompts = build_default_sample_prompts("ohwx woman", model_family="illustrious", training_goal="person")
    assert len(il_prompts) == 3
    assert "score_9" not in il_prompts[0]
    assert "masterpiece, best quality" in il_prompts[0]
    assert "--l 5.5" in il_prompts[0]
    assert "bad hands" in il_prompts[0]


def test_upgrade_legacy_sample_prompts_preserves_user_edits() -> None:
    legacy = [
        "ohwx woman, photo, realistic, close-up portrait --n blurry --w 832 --h 1152 --s 24 --l 4.5 --d 1001"
    ]
    user_edited = [
        "ohwx woman, custom editorial shot in neon rain --n watermark --w 832 --h 1152 --s 28 --l 5.0 --d 4242"
    ]

    upgraded_legacy = upgrade_legacy_sample_prompts(legacy, model_family="pony")
    assert "score_9, score_8_up, score_7_up" in upgraded_legacy[0]

    untouched_user = upgrade_legacy_sample_prompts(user_edited, model_family="pony")
    assert untouched_user == user_edited


# ---------------------------------------------------------------------------
# 5. Family-adaptive captions (score_*/rating_* only for Pony)
# ---------------------------------------------------------------------------

def test_family_adaptive_captions() -> None:
    assert "rating_safe" in tags_prompt_for_family("pony")
    assert "Do NOT include score_* or rating_*" in tags_prompt_for_family("sdxl")
    assert "Do NOT include score_* or rating_*" in tags_prompt_for_family("illustrious")

    raw = "score_9, rating_safe, 1girl, standing, soft lighting"
    pony_tags, pony_rating = parse_tags_and_rating(raw, model_family="pony")
    assert pony_rating == "rating_safe"
    assert "score_9" not in pony_tags

    sdxl_tags, sdxl_rating = parse_tags_and_rating(raw, model_family="sdxl")
    assert sdxl_rating == ""
    assert all(not t.startswith(("score_", "rating_")) for t in sdxl_tags)

    il_tags, il_rating = parse_tags_and_rating(raw, model_family="illustrious")
    assert il_rating == ""
    assert "1girl" in il_tags

    pony_cap = assemble_caption("ohwx", "pony", "standing indoors", ["1girl"], rating="rating_safe", use_pony_score_tags=True)
    assert "score_9" in pony_cap and "rating_safe" in pony_cap

    sdxl_cap = assemble_caption("ohwx", "sdxl", "standing indoors", ["1girl", "rating_safe", "score_9"], rating="rating_safe", use_pony_score_tags=True)
    assert "score_9" not in sdxl_cap and "rating_safe" not in sdxl_cap and "standing indoors" in sdxl_cap

    il_cap = assemble_caption("ohwx", "illustrious", "standing indoors", ["1girl", "rating_safe"], rating="rating_safe", use_pony_score_tags=True)
    assert "score_9" not in il_cap and "rating_safe" not in il_cap and "1girl" in il_cap


# ---------------------------------------------------------------------------
# 6. model_manager.py sub_architecture preservation & trigger word fix
# ---------------------------------------------------------------------------

def test_model_manager_preserves_sub_architecture_and_triggers(tmp_path: Path) -> None:
    meta = {
        "modelspec.title": "Illustrious Anime XL",
        "ss_tag_frequency": json.dumps({"10_ohwx": {"ohwx_char": 25, "blue dress": 12}}),
    }
    ckpt = _write_fake_safetensors(tmp_path / "custom_ckpt.safetensors", _sdxl_tensors(), metadata=meta)
    insp = inspect_safetensors(ckpt)
    assert insp["sub_architecture"] == "illustrious"
    assert insp["model_family"] == "illustrious"
    assert insp["trigger_words"][0]["tag"] == "ohwx_char"

    mm = ModelManager()
    lw = mm._inspect_lightweight(ckpt)
    assert lw["architecture"] == "sdxl"
    assert lw["sub_architecture"] == "illustrious"
    assert lw["model_family"] == "illustrious"
    assert "ohwx_char" in lw["embedded_triggers"]
    assert "blue dress" in lw["embedded_triggers"]


# ---------------------------------------------------------------------------
# 7. Preferences & steering support for sdxl, pony, illustrious, auto
# ---------------------------------------------------------------------------

def test_preferences_and_steering_support_all_families(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    store = PreferenceStore(tmp_path / "preferences")

    r_il = store.rate_image({
        "image_ref": "gallery:il_1",
        "verdict": "up",
        "model_family": "illustrious",
        "params": {"checkpoint": "noobai_v1.safetensors", "prompt": "1girl, park"},
    })
    assert r_il["record"]["model_family"] == "illustrious"

    r_auto = store.rate_image({
        "image_ref": "gallery:sdxl_1",
        "verdict": "up",
        "model_family": "auto",
        "params": {"checkpoint": "juggernaut_xl.safetensors", "prompt": "score_9, portrait"},
    })
    # auto resolves from checkpoint (never prompt!) -> sdxl
    assert r_auto["record"]["model_family"] == "sdxl"

    records = store.load_ratings()
    w_il, meta_il = filter_and_weight_ratings(records, model_family="illustrious", active_checkpoint="noobai_v1.safetensors")
    assert len(w_il) == 1
    assert meta_il["model_family"] == "illustrious"

    readiness_auto = evaluate_steering_readiness(records, model_family="auto", active_checkpoint="noobai_v1.safetensors")
    assert readiness_auto["model_family"] == "illustrious"
