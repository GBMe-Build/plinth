"""Comprehensive tests for Plinth updates: Forge proxy, PNG Info, cropper upgrades, and RunPod scripts."""

from __future__ import annotations

import base64
import io
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from app.main import app
from app.services.png_info import extract_png_parameters, parse_a1111_parameters

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    return TestClient(app)


def _make_png_bytes(w: int, h: int, color: tuple[int, int, int] = (90, 130, 190), parameters: str = "") -> bytes:
    img = Image.new("RGB", (w, h), color=color)
    buf = io.BytesIO()
    if parameters:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("parameters", parameters)
        img.save(buf, format="PNG", pnginfo=meta)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1 & 2. Shell script syntax and RunPod Forge Neo startup / Container Logs
# ---------------------------------------------------------------------------

def test_runpod_shell_scripts_syntax_and_flags() -> None:
    install_sh = REPO_ROOT / "runpod" / "install_forge_neo.sh"
    start_sh = REPO_ROOT / "runpod" / "start.sh"

    for script in (install_sh, start_sh):
        proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        assert proc.returncode == 0, f"bash -n failed on {script.name}: {proc.stderr}"

    install_text = install_sh.read_text(encoding="utf-8")
    assert "uv venv --seed --python 3.13" in install_text
    assert "-m pip --version" in install_text
    assert "https://download.pytorch.org/whl/cu128" in install_text
    assert "--api" in install_text
    assert "sd-civitai-browser-neo" in install_text
    assert "NeoMerger" in install_text

    start_text = start_sh.read_text(encoding="utf-8")
    assert "install_forge_neo.sh" not in start_text
    assert "forge-neo.log" not in start_text
    assert "https://github.com/GBMe-Build/plinth.git" in start_text


# ---------------------------------------------------------------------------
# 4. Auto-Match Orientations
# ---------------------------------------------------------------------------

def test_auto_match_orientations_endpoint(client: TestClient) -> None:
    setup = client.post(
        "/api/projects",
        json={"name": "orient_test", "target_width": 1024, "target_height": 1024},
    )
    assert setup.status_code == 200
    slug = setup.json()["project"]["slug"]

    files = [
        ("files", ("land.png", _make_png_bytes(1800, 1200), "image/png")),
        ("files", ("port.png", _make_png_bytes(1000, 1600), "image/png")),
        ("files", ("sq.png", _make_png_bytes(1200, 1200), "image/png")),
    ]
    up = client.post(f"/api/projects/{slug}/images", files=files)
    assert up.status_code == 200

    res = client.post(f"/api/projects/{slug}/crop/auto-match-orientations")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["updated_count"] == 3
    assert body["mixed_orientations"] is True

    by_name = {img["original_filename"]: img for img in body["images"]}
    # width >= height -> landscape 1152x832; height > width -> portrait 832x1152
    assert (by_name["land.png"]["target_width"], by_name["land.png"]["target_height"]) == (1152, 832)
    assert (by_name["sq.png"]["target_width"], by_name["sq.png"]["target_height"]) == (1152, 832)
    assert (by_name["port.png"]["target_width"], by_name["port.png"]["target_height"]) == (832, 1152)

    # Verify persisted on project reload
    reloaded = client.get(f"/api/projects/{slug}").json()["project"]
    re_by_name = {img["original_filename"]: img for img in reloaded["images"]}
    assert re_by_name["land.png"]["target_width"] == 1152
    assert re_by_name["port.png"]["target_height"] == 1152


# ---------------------------------------------------------------------------
# 5 & 6. Keep Full Resolution Crop Mode + Live Apply Crops Progress Tracking
# ---------------------------------------------------------------------------

def test_keep_full_resolution_and_live_crop_progress(client: TestClient) -> None:
    setup = client.post(
        "/api/projects",
        json={"name": "fullres_test", "target_width": 832, "target_height": 1152},
    )
    assert setup.status_code == 200
    slug = setup.json()["project"]["slug"]

    # Persist keep_full_resolution option
    opt = client.put(f"/api/projects/{slug}/crop/options", json={"keep_full_resolution": True})
    assert opt.status_code == 200
    assert opt.json()["keep_full_resolution"] is True
    assert client.get(f"/api/projects/{slug}").json()["project"]["keep_full_resolution"] is True

    # Upload high-res portrait photo (2000x3000) and high-res landscape photo (2600x1800)
    files = [
        ("files", ("hi_port.png", _make_png_bytes(2000, 3000), "image/png")),
        ("files", ("hi_land.png", _make_png_bytes(2600, 1800), "image/png")),
    ]
    up = client.post(f"/api/projects/{slug}/images", files=files)
    assert up.status_code == 200
    images = up.json()["images"]

    crops = [
        {
            "image_id": img["id"],
            "x": img["crop"]["x"],
            "y": img["crop"]["y"],
            "w": img["crop"]["w"],
            "h": img["crop"]["h"],
            "target_width": img["target_width"],
            "target_height": img["target_height"],
        }
        for img in images
    ]

    # Start live background crop job
    start = client.post(
        f"/api/projects/{slug}/crop/start",
        json={"crops": crops, "output_format": "png", "keep_full_resolution": True},
    )
    assert start.status_code == 200

    # Poll until completed
    final_prog: dict[str, Any] = {}
    for _ in range(50):
        prog = client.get(f"/api/projects/{slug}/crop/progress").json()
        final_prog = prog
        if prog["status"] in ("completed", "error"):
            break
        time.sleep(0.05)

    assert final_prog["status"] == "completed"
    assert final_prog["completed"] == 2
    assert final_prog["total"] == 2
    assert final_prog["percent"] == 100
    result = final_prog["result"]
    assert result["keep_full_resolution"] is True
    assert result["enable_bucket"] is True

    # Verify cropped files on disk kept full original cropped resolution (> 1152)
    cropped_dir = Path(result["cropped_dir"])
    for img in result["images"]:
        out_path = cropped_dir / img["cropped_filename"]
        assert out_path.exists()
        with Image.open(out_path) as im:
            assert max(im.size) > 1500, f"Expected full resolution, got {im.size}"

    # Verify exported Dataset ZIP also contains the full-resolution images
    zip_res = client.get(f"/api/projects/{slug}/dataset.zip")
    assert zip_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
        png_names = [n for n in zf.namelist() if n.endswith(".png")]
        assert len(png_names) == 2
        with Image.open(io.BytesIO(zf.read(png_names[0]))) as im:
            assert max(im.size) > 1500


# ---------------------------------------------------------------------------
# 7a. PNG Info Parser (LoRAs, Sampler, Scheduler, Seed, Hires Fix)
# ---------------------------------------------------------------------------

def test_png_info_parser_and_offline_endpoint(client: TestClient) -> None:
    sample_params = (
        "studio portrait of ohwx woman, soft gallery lighting, <lora:holly_v1-000008:0.85>, "
        "<lora:detail_tweaker_xl:0.4>\n"
        "Negative prompt: blurry, lowres, bad hands\n"
        "Steps: 28, Sampler: DPM++ 2M, Schedule type: Karras, CFG scale: 5.5, Seed: 42424242, "
        "Size: 832x1152, Model hash: abcdef1234, Model: RealTastic_Pro_V2, "
        "Denoising strength: 0.35, Clip skip: 2, Hires upscale: 1.5, Hires steps: 14, "
        "Hires upscaler: 4x-UltraSharp"
    )
    parsed = parse_a1111_parameters(sample_params)
    assert parsed["prompt"] == "studio portrait of ohwx woman, soft gallery lighting"
    assert parsed["negative_prompt"] == "blurry, lowres, bad hands"
    assert parsed["loras"] == [
        {"name": "holly_v1-000008", "weight": 0.85},
        {"name": "detail_tweaker_xl", "weight": 0.4},
    ]
    assert parsed["steps"] == 28
    assert parsed["sampler"] == "DPM++ 2M"
    assert parsed["scheduler"] == "Karras"
    assert parsed["cfg_scale"] == 5.5
    assert parsed["seed"] == 42424242
    assert parsed["width"] == 832
    assert parsed["height"] == 1152
    assert parsed["model"] == "RealTastic_Pro_V2"
    assert parsed["enable_hr"] is True
    assert parsed["hr_upscaler"] == "4x-UltraSharp"
    assert parsed["hr_scale"] == 1.5
    assert parsed["hr_second_pass_steps"] == 14
    assert parsed["denoising_strength"] == 0.35

    png_bytes = _make_png_bytes(64, 64, parameters=sample_params)
    assert extract_png_parameters(png_bytes) == sample_params

    # Works via multipart upload even when Forge is offline
    up = client.post("/api/forge/png-info", files={"file": ("sample.png", png_bytes, "image/png")})
    assert up.status_code == 200
    data = up.json()
    assert data["source"] == "local"
    assert data["has_metadata"] is True
    assert data["parsed"]["seed"] == 42424242
    assert data["parsed"]["hr_upscaler"] == "4x-UltraSharp"
    assert len(data["parsed"]["loras"]) == 2

    # Works via base64 JSON too
    b64_res = client.post(
        "/api/forge/png-info/base64",
        json={"image": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")},
    )
    assert b64_res.status_code == 200
    assert b64_res.json()["parsed"]["sampler"] == "DPM++ 2M"


# ---------------------------------------------------------------------------
# 7b. Forge Proxy Routes (mocked httpx + graceful offline handling)
# ---------------------------------------------------------------------------

def _mock_async_client(response_map: dict[str, Any]) -> MagicMock:
    async def _request(method: str, url: str, json: Any = None) -> MagicMock:
        resp = MagicMock()
        resp.status_code = 200
        for key, payload in response_map.items():
            if key in url:
                resp.json.return_value = payload
                resp.text = ""
                return resp
        resp.status_code = 404
        resp.text = "Not found"
        return resp

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.request = AsyncMock(side_effect=_request)
    return mock_client


def test_forge_proxy_routes_online_and_merges_project_loras(client: TestClient, tmp_path: Path) -> None:
    # Create a project with a dummy saved epoch .safetensors
    setup = client.post("/api/projects", json={"name": "holly_hendrix"})
    slug = setup.json()["project"]["slug"]
    out_dir = tmp_path / "lora" / slug / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "holly_hendrix-000008.safetensors").write_bytes(b"0" * 1024)

    mock_responses = {
        "/sdapi/v1/options": {"sd_model_checkpoint": "RealTastic_Pro_V2.safetensors"},
        "/sdapi/v1/sd-models": [{"title": "RealTastic_Pro_V2.safetensors", "model_name": "RealTastic_Pro_V2"}],
        "/sdapi/v1/loras": [{"name": "style_film", "alias": "style_film", "path": "/models/Lora/style_film.safetensors"}],
        "/sdapi/v1/samplers": [{"name": "Euler a"}, {"name": "DPM++ 2M"}],
        "/sdapi/v1/schedulers": [{"name": "automatic", "label": "Automatic"}, {"name": "karras", "label": "Karras"}],
        "/sdapi/v1/upscalers": [{"name": "Latent"}, {"name": "4x-UltraSharp"}],
        "/sdapi/v1/txt2img": {
            "images": [base64.b64encode(_make_png_bytes(64, 64)).decode("ascii")],
            "info": '{"seed": 987654, "all_seeds": [987654]}',
        },
        "/sdapi/v1/progress": {"progress": 0.5, "state": {"sampling_step": 12, "sampling_steps": 24}},
        "/sdapi/v1/interrupt": {},
    }

    with patch("app.services.forge_proxy.httpx.AsyncClient", return_value=_mock_async_client(mock_responses)):
        st = client.get("/api/forge/status").json()
        assert st["online"] is True
        assert st["current_model"] == "RealTastic_Pro_V2.safetensors"

        models = client.get("/api/forge/sd-models").json()
        assert models[0]["model_name"] == "RealTastic_Pro_V2"

        loras = client.get("/api/forge/loras").json()
        assert loras["online"] is True
        lora_names = [l["name"] for l in loras["loras"]]
        assert "holly_hendrix-000008" in lora_names
        assert "style_film" in lora_names

        assert client.get("/api/forge/samplers").json()[0]["name"] == "Euler a"
        assert client.get("/api/forge/schedulers").json()[1]["label"] == "Karras"
        assert client.get("/api/forge/upscalers").json()[1]["name"] == "4x-UltraSharp"

        opt_post = client.post("/api/forge/options", json={"sd_model_checkpoint": "RealTastic_Pro_V2.safetensors"})
        assert opt_post.status_code == 200

        gen = client.post("/api/forge/txt2img", json={"prompt": "test portrait", "steps": 20})
        assert gen.status_code == 200
        assert gen.json()["parsed_info"]["seed"] == 987654

        prog = client.get("/api/forge/progress").json()
        assert prog["progress"] == 0.5

        intr = client.post("/api/forge/interrupt")
        assert intr.status_code == 200

    # Quick Epoch Compare project listing
    pe = client.get("/api/forge/project-epochs").json()
    assert len(pe["projects"]) == 1
    assert pe["projects"][0]["epochs"][0]["stem"] == "holly_hendrix-000008"


def test_forge_proxy_handles_offline_gracefully(client: TestClient) -> None:
    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    mock_client.request = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))

    with patch("app.services.forge_proxy.httpx.AsyncClient", return_value=mock_client):
        st = client.get("/api/forge/status")
        assert st.status_code == 200
        assert st.json()["online"] is False

        # /api/forge/loras still succeeds and returns local project LoRAs even when Forge is offline
        loras = client.get("/api/forge/loras")
        assert loras.status_code == 200
        assert loras.json()["online"] is False

        # Action endpoints return clean 503 with helpful detail
        gen = client.post("/api/forge/txt2img", json={"prompt": "test"})
        assert gen.status_code == 503
        assert "7860" in gen.json()["detail"]
