"""Post-generation Apply Hires Fix (img2img) and unique gallery filenames."""

from __future__ import annotations

import base64
import io
import json
import re
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from app.main import build_post_hires_img2img_payload, hires_target_size, make_gallery_filename


def _png_b64(w: int, h: int) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 140, 160)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _mock_forge(handler) -> MagicMock:
    async def _request(method: str, url: str, json: Any = None) -> MagicMock:
        resp = MagicMock()
        resp.status_code = 200
        resp.text = ""
        resp.json.return_value = handler(url, json)
        return resp

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.request = AsyncMock(side_effect=_request)
    return mock_client


def test_hires_target_size_rounds_to_8() -> None:
    assert hires_target_size(832, 1152, 1.5) == (1248, 1728)
    assert hires_target_size(832, 1216, 1.5) == (1248, 1824)
    assert hires_target_size(1024, 1024, 1.3) == (1328, 1328)


def test_post_hires_payload_uses_hires_steps_only_and_same_settings() -> None:
    params = {
        "prompt": "portrait <lora:holly:0.80>",
        "negative_prompt": "blurry",
        "sampler_name": "DPM++ 2M",
        "scheduler": "Karras",
        "cfg_scale": 5.5,
        "steps": 28,
        "seed": 4242,
        "width": 832,
        "height": 1152,
        "override_settings": {"CLIP_stop_at_last_layers": 2},
    }
    payload, tw, th = build_post_hires_img2img_payload(
        {
            "image": "data:image/png;base64," + _png_b64(832, 1152),
            "width": 832,
            "height": 1152,
            "seed": 4242,
            "hr_scale": 1.5,
            "hr_second_pass_steps": 12,
            "denoising_strength": 0.35,
            "params": params,
        }
    )
    assert (tw, th) == (1248, 1728)
    assert payload["width"] == 1248 and payload["height"] == 1728
    assert payload["steps"] == 12  # hires steps only, not the base 28
    assert payload["denoising_strength"] == 0.35
    assert payload["prompt"] == params["prompt"]
    assert payload["negative_prompt"] == "blurry"
    assert payload["sampler_name"] == "DPM++ 2M"
    assert payload["scheduler"] == "Karras"
    assert payload["cfg_scale"] == 5.5
    assert payload["seed"] == 4242
    assert payload["override_settings"]["CLIP_stop_at_last_layers"] == 2
    assert payload["init_images"][0] == _png_b64(832, 1152)
    assert "enable_hr" not in payload and "hr_additional_modules" not in payload


def test_post_hires_endpoint_calls_img2img_and_saves_hr_file(client: TestClient) -> None:
    calls: list[tuple[str, Any]] = []

    def handler(url: str, body: Any) -> Any:
        calls.append((url, body))
        return {"images": [_png_b64(1248, 1728)], "info": json.dumps({"seed": 4242, "all_seeds": [4242]})}

    with patch("app.services.forge_proxy.httpx.AsyncClient", return_value=_mock_forge(handler)):
        res = client.post(
            "/api/forge/hires-fix",
            json={
                "image": _png_b64(832, 1152),
                "width": 832,
                "height": 1152,
                "seed": 4242,
                "hr_scale": 1.5,
                "hr_upscaler": "None",
                "hr_second_pass_steps": 10,
                "denoising_strength": 0.4,
                "params": {"prompt": "p", "steps": 28, "seed": 4242},
            },
        )
    assert res.status_code == 200
    data = res.json()
    assert [u for u, _ in calls] == ["http://127.0.0.1:7860/sdapi/v1/img2img"] or all("img2img" in u for u, _ in calls)
    assert calls[0][1]["steps"] == 10
    assert data["hires_target"] == {"width": 1248, "height": 1728}
    g = data["gallery"][0]
    assert re.match(r"^plinth_\d{8}-\d{6}_4242_hr_[a-z0-9]{4}\.png$", g["filename"])
    assert (g["width"], g["height"]) == (1248, 1728)

    img = client.get(g["url"])
    assert img.status_code == 200
    assert img.headers["content-type"] == "image/png"
    assert img.headers["content-disposition"] == f'inline; filename="{g["filename"]}"'


def test_post_hires_named_upscaler_uses_extras_first(client: TestClient) -> None:
    calls: list[str] = []

    def handler(url: str, body: Any) -> Any:
        calls.append(url)
        if "extra-single-image" in url:
            assert body["upscaler_1"] == "4x-UltraSharp"
            assert (body["upscaling_resize_w"], body["upscaling_resize_h"]) == (1248, 1728)
            return {"image": _png_b64(1248, 1728)}
        return {"images": [_png_b64(1248, 1728)], "info": "{}"}

    with patch("app.services.forge_proxy.httpx.AsyncClient", return_value=_mock_forge(handler)):
        res = client.post(
            "/api/forge/hires-fix",
            json={"image": _png_b64(832, 1152), "width": 832, "height": 1152, "hr_scale": 1.5, "hr_upscaler": "4x-UltraSharp", "params": {"seed": 7}},
        )
    assert res.status_code == 200
    assert "extra-single-image" in calls[0] and "img2img" in calls[1]
    assert res.json()["hires_upscaler_used"] == "4x-UltraSharp"


def test_post_hires_rejects_scale_not_above_one(client: TestClient) -> None:
    res = client.post("/api/forge/hires-fix", json={"image": _png_b64(8, 8), "width": 832, "height": 1152, "hr_scale": 1.0})
    assert res.status_code == 400


def test_txt2img_saves_unique_gallery_files(client: TestClient) -> None:
    def handler(url: str, body: Any) -> Any:
        return {
            "images": [_png_b64(832, 1152), _png_b64(832, 1152)],
            "info": json.dumps({"seed": 111, "all_seeds": [111, 112]}),
        }

    with patch("app.services.forge_proxy.httpx.AsyncClient", return_value=_mock_forge(handler)):
        data = client.post("/api/forge/txt2img", json={"prompt": "x", "seed": -1}).json()
    names = [g["filename"] for g in data["gallery"]]
    assert len(set(names)) == 2
    assert re.match(r"^plinth_\d{8}-\d{6}_111_[a-z0-9]{4}\.png$", names[0])
    assert re.match(r"^plinth_\d{8}-\d{6}_112_[a-z0-9]{4}\.png$", names[1])
    assert data["gallery"][0]["width"] == 832 and data["gallery"][0]["height"] == 1152


def test_gallery_endpoint_validates_filenames(client: TestClient) -> None:
    for bad in ["..%2F..%2Fetc%2Fpasswd", "download.png", "plinth_20261219-120000_1_abcd.jpg", "plinth_20261219-120000_1_ABCD.png"]:
        assert client.get("/api/forge/gallery/" + bad).status_code == 404
    missing = make_gallery_filename(5)
    assert client.get("/api/forge/gallery/" + missing).status_code == 404


def test_frontend_uses_unique_download_names_and_inplace_hires() -> None:
    from pathlib import Path

    js = (Path(__file__).resolve().parents[1] / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert "/api/forge/hires-fix" in js
    assert "dlLink.download = item.filename" in js
    assert "dl.download = item.filename" in js
    assert "runForgeGenerate(hrPayload" not in js
