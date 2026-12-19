"""Audit tests: optimized Kohya config, trigger-first captions, Forge VAE/CLIP skip overrides, Generate UI."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.main import normalize_txt2img_overrides
from app.services.captions import assemble_caption, ensure_trigger_prefix
from app.services.gpu import get_memory_profile
from app.services.joycaption_worker import PERSON_SENTENCE_PROMPT, sentence_prompt_for_goal
from app.services.training_plan import (
    build_default_sample_prompts,
    calculate_training_plan,
    generate_dataset_toml,
    generate_training_toml,
    upgrade_legacy_sample_prompts,
)

GPU_24 = {"available": True, "vram_gb": 24.0, "memory_profile": get_memory_profile(24.0)}
GPU_48 = {"available": True, "vram_gb": 48.0, "memory_profile": get_memory_profile(48.0)}


def _project(goal: str = "person", trigger: str = "holly hendrix") -> dict:
    return {
        "slug": "audit",
        "trigger_word": trigger,
        "model_family": "pony",
        "training_goal": goal,
        "base_model_path": "/workspace/models/checkpoints/RealTastic_Pro_V2.safetensors",
        "vae_mode": "baked",
        "target_width": 832,
        "target_height": 1152,
    }


def test_goal_learning_rates_lowered_for_text_encoder():
    expected = {
        "person": (1e-5, 1e-4),
        "detail": (5e-6, 7e-5),
        "style": (1e-5, 8e-5),
        "pose": (1.5e-5, 9e-5),
    }
    for goal, (te, unet) in expected.items():
        plan = calculate_training_plan(_project(goal), 28, GPU_24)
        assert math.isclose(plan["text_encoder_lr"], te, rel_tol=1e-6), goal
        assert math.isclose(plan["unet_lr"], unet, rel_tol=1e-6), goal
        assert plan["lr_scheduler"] == "cosine"


def test_keep_tokens_counts_comma_segments_not_words():
    assert calculate_training_plan(_project(trigger="holly hendrix"), 28, GPU_24)["keep_tokens"] == 1
    assert calculate_training_plan(_project(trigger="ohwx"), 28, GPU_24)["keep_tokens"] == 1
    # Legacy saved override equal to the old word count is migrated back to 1
    migrated = calculate_training_plan(_project(trigger="holly hendrix"), 28, GPU_24, overrides={"keep_tokens": 2})
    assert migrated["keep_tokens"] == 1


def test_training_and_dataset_toml_audited_keys(tmp_path: Path):
    proj = _project()
    plan = calculate_training_plan(proj, 30, GPU_24)
    tr = tomllib.loads(
        generate_training_toml(proj, plan, tmp_path / "dataset.toml", tmp_path / "out", tmp_path / "sp.txt")
    )
    assert tr["text_encoder_lr"] == 1e-5
    assert tr["lr_scheduler"] == "cosine"
    assert "lr_scheduler_num_cycles" not in tr
    expected_steps = math.ceil(30 * plan["repeats"] / plan["batch_size"]) * plan["epochs"]
    assert tr["lr_warmup_steps"] == max(1, round(expected_steps * 0.10))
    assert plan["total_steps"] == expected_steps
    assert tr["max_token_length"] == 225
    assert tr["noise_offset"] == 0.03
    assert tr["min_snr_gamma"] == 5.0
    assert tr["network_dim"] == 32 and tr["network_alpha"] == 16
    assert tr["no_half_vae"] is True
    assert tr["mixed_precision"] == "bf16" and tr["save_precision"] == "bf16"
    assert "clip_skip" not in tr

    ds = tomllib.loads(generate_dataset_toml(proj, tmp_path / "img", plan))
    assert ds["general"]["shuffle_caption"] is True
    assert ds["general"]["keep_tokens"] == 1
    subset = ds["datasets"][0]["subsets"][0]
    assert subset["keep_tokens"] == 1
    assert subset["caption_dropout_rate"] == 0.05
    assert subset["caption_tag_dropout_rate"] == 0.0


def test_warmup_accounts_for_batch_size_override(tmp_path: Path):
    proj = _project()
    plan = calculate_training_plan(proj, 30, GPU_48, overrides={"epochs": 6})
    tr = tomllib.loads(generate_training_toml(proj, plan, tmp_path / "d.toml", tmp_path / "o"))
    steps = math.ceil(30 * plan["repeats"] / plan["batch_size"]) * 6
    assert tr["lr_warmup_steps"] == max(1, round(steps * 0.10))


def test_noise_offset_override_zero_omits_key(tmp_path: Path):
    proj = _project()
    plan = calculate_training_plan(proj, 30, GPU_24)
    plan["noise_offset"] = 0
    tr = tomllib.loads(generate_training_toml(proj, plan, tmp_path / "d.toml", tmp_path / "o"))
    assert "noise_offset" not in tr


def test_sample_prompts_include_pony_scores_and_diverse_poses():
    prompts = build_default_sample_prompts("holly hendrix", "pony", "person")
    assert len(prompts) == 1  # default is a single preview prompt; users add more on Step 4
    assert all(p.startswith("holly hendrix, score_9, score_8_up, score_7_up") for p in prompts)
    assert "waist-up portrait" in prompts[0].lower()
    sdxl = build_default_sample_prompts("ohwx", "sdxl", "person")
    assert all("score_9" not in p for p in sdxl)
    upgraded = upgrade_legacy_sample_prompts(["holly hendrix, photo, realistic, portrait --d 1"], "pony")
    assert upgraded[0].startswith("holly hendrix, score_9, score_8_up, score_7_up, photo")


def test_captions_always_lead_with_trigger_segment():
    pony = assemble_caption("holly hendrix", "pony", "standing, head tilted, side view.", ["1girl"], "rating_safe", True)
    assert pony.startswith("holly hendrix, score_9")
    assert ", standing, head tilted, side view" in pony
    legacy = "score_9, score_8_up, score_7_up, holly hendrix, photo, realistic, standing"
    assert ensure_trigger_prefix(legacy, "holly hendrix").startswith("holly hendrix, score_9")
    assert ensure_trigger_prefix("photo, park", "ohwx").startswith("ohwx, photo, park")


def test_person_joycaption_prompt_describes_pose_and_omits_identity():
    prompt = sentence_prompt_for_goal("person")
    assert prompt == PERSON_SENTENCE_PROMPT
    for cue in ("pose", "head tilt", "camera angle", "framing", "expression", "outfit", "lighting", "background"):
        assert cue in prompt
    assert "comma-separated" in prompt
    assert "hair color" in prompt and "eye color" in prompt


def test_normalize_txt2img_overrides():
    out = normalize_txt2img_overrides(
        {
            "prompt": "x",
            "clip_skip": "2",
            "model_preset": "sdxl",
            "distilled_cfg_scale": 3.5,
            "override_settings": {"sd_vae": "sdxl_vae.safetensors"},
        }
    )
    assert out["override_settings"] == {"sd_vae": "sdxl_vae.safetensors", "CLIP_stop_at_last_layers": 2}
    assert out["override_settings_restore_afterwards"] is True
    assert "distilled_cfg_scale" not in out and "clip_skip" not in out

    auto = normalize_txt2img_overrides({"prompt": "x", "clip_skip": "auto", "override_settings": {"sd_vae": "Automatic"}})
    assert "override_settings" not in auto

    flux = normalize_txt2img_overrides({"prompt": "x", "model_preset": "flux", "distilled_cfg_scale": 3.5})
    assert flux["distilled_cfg_scale"] == 3.5


def _mock_client(response_map, calls):
    async def _request(method, url, json=None):
        calls.append((method, url, json))
        resp = MagicMock()
        resp.status_code = 200
        for key, payload in response_map.items():
            if key in url:
                resp.json.return_value = payload
                resp.text = ""
                return resp
        resp.status_code = 404
        resp.text = "nf"
        return resp

    c = MagicMock()
    c.__aenter__ = AsyncMock(return_value=c)
    c.__aexit__ = AsyncMock(return_value=False)
    c.request = AsyncMock(side_effect=_request)
    return c


def test_vae_proxy_and_lora_refresh_and_txt2img_forwarding(client: TestClient):
    calls: list = []
    responses = {
        "/sdapi/v1/sd-vae": [{"model_name": "sdxl_vae.safetensors", "filename": "/m/sdxl_vae.safetensors"}],
        "/sdapi/v1/refresh-loras": {},
        "/sdapi/v1/loras": [],
        "/sdapi/v1/txt2img": {"images": [], "info": "{}"},
    }
    with patch("app.services.forge_proxy.httpx.AsyncClient", return_value=_mock_client(responses, calls)):
        vaes = client.get("/api/forge/vaes").json()
        names = [v["model_name"] for v in vaes["vaes"]]
        assert names[:2] == ["Automatic", "None"]
        assert "sdxl_vae.safetensors" in names

        client.get("/api/forge/loras")
        assert any(m == "POST" and "refresh-loras" in u for m, u, _ in calls)

        res = client.post(
            "/api/forge/txt2img",
            json={"prompt": "p", "override_settings": {"CLIP_stop_at_last_layers": 2, "sd_vae": "None"}},
        )
        assert res.status_code == 200
        sent = [j for m, u, j in calls if u.endswith("/sdapi/v1/txt2img")][-1]
        assert sent["override_settings"]["CLIP_stop_at_last_layers"] == 2
        assert sent["override_settings"]["sd_vae"] == "None"
        assert sent["override_settings_restore_afterwards"] is True


def test_vae_proxy_offline_still_lists_automatic_and_none(client: TestClient):
    import httpx

    c = MagicMock()
    c.__aenter__ = AsyncMock(return_value=c)
    c.__aexit__ = AsyncMock(return_value=False)
    c.request = AsyncMock(side_effect=httpx.ConnectError("refused"))
    with patch("app.services.forge_proxy.httpx.AsyncClient", return_value=c):
        data = client.get("/api/forge/vaes").json()
    assert data["online"] is False
    assert [v["model_name"] for v in data["vaes"]] == ["Automatic", "None"]


def test_generate_ui_top_button_lightbox_and_presets(client: TestClient):
    html = client.get("/").text
    for element_id in (
        "genTopActionBar", "genRunBtn", "genInterruptBtn", "forgeStatusBadgeTop", "genModelPresetPills",
        "genClipSkipSelect", "genVaeSelect", "genDistilledCfg", "imageLightbox", "lightboxCloseBtn",
        "lightboxPrevBtn", "lightboxNextBtn", "lightboxDownloadBtn", "lightboxHiresBtn", "lightboxPngInfoBtn",
    ):
        assert f'id="{element_id}"' in html, element_id
    assert html.count('id="genRunBtn"') == 1
    assert html.index('id="genRunBtn"') < html.index('id="genPrompt"')
    js = client.get("/static/app.js").text
    assert 'openLightbox("gallery"' in js and 'openLightbox("compare"' in js
    assert "override_settings_restore_afterwards" in js
    assert "p.clip_skip" in js
