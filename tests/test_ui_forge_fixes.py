"""Focused tests: Hires Fix hr_additional_modules normalization, PNG Info parsing, active training."""

from __future__ import annotations

import base64
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import normalize_txt2img_overrides
from app.services.png_info import parse_a1111_parameters
from app.services.trainer import training_runner


def test_hr_additional_modules_defaults_when_hires_enabled_and_missing_or_none() -> None:
    assert normalize_txt2img_overrides({"prompt": "x", "enable_hr": True})["hr_additional_modules"] == ["Use same choices"]
    assert normalize_txt2img_overrides({"enable_hr": True, "hr_additional_modules": None})["hr_additional_modules"] == ["Use same choices"]
    assert normalize_txt2img_overrides({"enable_hr": True, "hr_additional_modules": []})["hr_additional_modules"] == ["Use same choices"]
    assert normalize_txt2img_overrides({"enable_hr": "true", "hr_additional_modules": ""})["hr_additional_modules"] == ["Use same choices"]


def test_hr_additional_modules_preserved_when_explicit() -> None:
    out = normalize_txt2img_overrides({"enable_hr": True, "hr_additional_modules": ["clip_l.safetensors"]})
    assert out["hr_additional_modules"] == ["clip_l.safetensors"]
    out = normalize_txt2img_overrides({"enable_hr": True, "hr_additional_modules": ["Use same choices"]})
    assert out["hr_additional_modules"] == ["Use same choices"]


def test_hr_additional_modules_not_added_without_hires() -> None:
    out = normalize_txt2img_overrides({"prompt": "x", "enable_hr": False})
    assert "hr_additional_modules" not in out
    out = normalize_txt2img_overrides({"prompt": "x", "enable_hr": False, "hr_additional_modules": None})
    assert "hr_additional_modules" not in out


def test_hr_upscaler_none_string_passes_through_and_null_becomes_none() -> None:
    assert normalize_txt2img_overrides({"enable_hr": True, "hr_upscaler": "None"})["hr_upscaler"] == "None"
    assert normalize_txt2img_overrides({"enable_hr": True, "hr_upscaler": None})["hr_upscaler"] == "None"
    assert normalize_txt2img_overrides({"enable_hr": True, "hr_upscaler": "Latent"})["hr_upscaler"] == "Latent"


def test_txt2img_endpoint_forwards_hr_additional_modules(client: TestClient) -> None:
    captured: dict[str, Any] = {}

    async def _request(method: str, url: str, json: Any = None) -> MagicMock:
        captured.update(json or {})
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"images": [], "info": "{}"}
        resp.text = ""
        return resp

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.request = AsyncMock(side_effect=_request)

    with patch("app.services.forge_proxy.httpx.AsyncClient", return_value=mock_client):
        res = client.post("/api/forge/txt2img", json={"prompt": "p", "enable_hr": True, "hr_upscaler": "None"})
    assert res.status_code == 200
    assert captured["hr_additional_modules"] == ["Use same choices"]
    assert captured["hr_upscaler"] == "None"


def test_png_info_parses_vae_clip_skip_hires_none_and_lora_hashes() -> None:
    raw = (
        "portrait of ohwx woman <lora:holly_v1:0.8>\n"
        "Negative prompt: blurry\n"
        "Steps: 30, Sampler: Euler a, Schedule type: Karras, CFG scale: 6, Seed: 123456789012, "
        "Size: 832x1152, Model hash: abcd1234, Model: ponyReal, VAE hash: 63aeecb9, "
        "VAE: sdxl_vae.safetensors, Denoising strength: 0.4, Clip skip: 2, "
        "Hires upscale: 1.5, Hires steps: 10, Hires upscaler: None, "
        'Lora hashes: "holly_v1: 1111aaaa"'
    )
    p = parse_a1111_parameters(raw)
    assert p["vae"] == "sdxl_vae.safetensors"
    assert p["vae_hash"] == "63aeecb9"
    assert p["clip_skip"] == 2
    assert p["enable_hr"] is True
    assert p["hr_upscaler"] == "None"
    assert p["hr_scale"] == 1.5
    assert p["hr_second_pass_steps"] == 10
    assert p["denoising_strength"] == 0.4
    assert p["scheduler"] == "Karras"
    assert p["seed"] == 123456789012
    assert p["loras"] == [{"name": "holly_v1", "weight": 0.8}]
    assert p["lora_hashes"] == {"holly_v1": "1111aaaa"}
    assert p["prompt"] == "portrait of ohwx woman"
    assert "VAE" not in p["extra"]


def test_png_info_uses_lora_hashes_when_prompt_has_no_lora_tags() -> None:
    raw = (
        "a cat\n"
        "Steps: 20, Sampler: Euler, CFG scale: 7, Seed: 5, Size: 512x768, "
        'Lora hashes: "style_a: aaaa, detail_b: bbbb"'
    )
    p = parse_a1111_parameters(raw)
    assert [l["name"] for l in p["loras"]] == ["style_a", "detail_b"]
    assert p["enable_hr"] is False
    assert p["vae"] is None


def test_active_training_endpoint_lists_running_runs(client: TestClient) -> None:
    slug = client.post("/api/projects", json={"name": "active run"}).json()["project"]["slug"]
    assert client.get("/api/training/active").json() == {"active": [], "running": False}

    proc = MagicMock()
    proc.poll.return_value = None
    with training_runner._lock:
        training_runner._states[slug] = {
            "status": "running", "current_step": 12, "total_steps": 100,
            "current_epoch": 1, "total_epochs": 8, "percent": 12.0, "started_at": None,
        }
        training_runner._procs[slug] = proc
    try:
        data = client.get("/api/training/active").json()
        assert data["running"] is True
        assert data["active"][0]["slug"] == slug
        assert data["active"][0]["name"] == "active run"
        assert data["active"][0]["current_step"] == 12

        with training_runner._lock:
            training_runner._states[slug]["status"] = "completed"
        assert client.get("/api/training/active").json()["running"] is False
    finally:
        with training_runner._lock:
            training_runner._states.pop(slug, None)
            training_runner._procs.pop(slug, None)


def test_frontend_contains_fix_hooks() -> None:
    from pathlib import Path

    static = Path(__file__).resolve().parents[1] / "app" / "static"
    js = (static / "app.js").read_text(encoding="utf-8")
    html = (static / "index.html").read_text(encoding="utf-8")
    assert 'hr_additional_modules = ["Use same choices"]' in js
    assert "/api/training/active" in js
    assert "lora-chip-weight-input" in js
    assert 'id="trainingIndicatorPill"' in html
    assert '<option value="None" selected>None</option>' in html
