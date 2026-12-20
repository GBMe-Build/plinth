"""Tests for the 6 UI/UX polish items and 100% Forge-free Plinth Native architecture."""

from __future__ import annotations

import base64
import io
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.gallery_store import gallery_store

REPO_ROOT = Path(__file__).resolve().parents[1]
CHROME = "/usr/bin/google-chrome"


def _make_png_bytes(color=(90, 140, 210), size=(64, 64)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_start_sh_forge_free_and_valid() -> None:
    start_sh = REPO_ROOT / "runpod" / "start.sh"
    proc = subprocess.run(["bash", "-n", str(start_sh)], capture_output=True, text=True)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    text = start_sh.read_text(encoding="utf-8")
    assert "install_forge_neo.sh" not in text
    assert "7860" not in text
    assert "forge-neo.log" not in text
    for required_dir in (
        "/workspace/models/checkpoints",
        "/workspace/models/loras",
        "/workspace/models/vae",
        "/workspace/models/text_encoder",
        "/workspace/models/embeddings",
        "/workspace/models/upscalers",
        "/workspace/plinth/presets",
        "/workspace/plinth/gallery",
        "/workspace/plinth/native_extras",
    ):
        assert required_dir in text
    assert "aria2" in text
    assert "compel" in text and "spandrel" in text
    assert "--port 8080" in text


def test_engine_models_native_complete_without_forge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    for sub in ("checkpoints", "loras", "vae", "text_encoder", "upscalers"):
        (tmp_path / "models" / sub).mkdir(parents=True, exist_ok=True)

    (tmp_path / "models" / "checkpoints" / "RealTastic_Pro_V2.safetensors").write_bytes(b"ckpt")
    (tmp_path / "models" / "loras" / "detail_slider.safetensors").write_bytes(b"lora")
    (tmp_path / "models" / "loras" / "detail_slider.safetensors.plinth.json").write_text(
        json.dumps({"trigger_words": ["sharp_skin", "natural_pores"], "recommended_weight": 0.65}),
        encoding="utf-8",
    )
    proj_out = tmp_path / "lora" / "my_char" / "output"
    proj_out.mkdir(parents=True, exist_ok=True)
    (proj_out / "my_char-000008.safetensors").write_bytes(b"epoch")
    (tmp_path / "models" / "vae" / "sdxl_vae.safetensors").write_bytes(b"vae")
    (tmp_path / "models" / "text_encoder" / "clip_l.safetensors").write_bytes(b"te")
    (tmp_path / "models" / "upscalers" / "4x-UltraSharp.pth").write_bytes(b"up")

    client = TestClient(app)

    # Engine defaults to native without Forge
    st = client.get("/api/engine/status")
    assert st.status_code == 200
    assert st.json()["engine"] == "native"

    res = client.get("/api/engine/models")
    assert res.status_code == 200
    data = res.json()

    assert any(c["filename"] == "RealTastic_Pro_V2.safetensors" for c in data["checkpoints"])
    lora_by_name = {l["name"]: l for l in data["loras"]}
    assert "my_char-000008" in lora_by_name
    assert lora_by_name["my_char-000008"]["source"] == "project"
    assert lora_by_name["my_char-000008"].get("project_name") == "my_char"
    assert "detail_slider" in lora_by_name
    assert lora_by_name["detail_slider"].get("trigger_words") == ["sharp_skin", "natural_pores"]
    assert lora_by_name["detail_slider"].get("recommended_weight") == 0.65

    assert any(v["model_name"] == "sdxl_vae.safetensors" for v in data["vaes"])
    assert any(m["filename"] == "clip_l.safetensors" for m in data["modules"])
    assert "Automatic" in data["schedulers"]
    assert "Euler a" in data["samplers"]
    assert data["upscalers"][0] == "None"
    assert "4x-UltraSharp" in data["upscalers"]

    # Recording active state feeds Merge -> Save Current Active Model without Forge
    act = client.post(
        "/api/engine/active-state",
        json={"checkpoint": "RealTastic_Pro_V2.safetensors", "vae": "sdxl_vae.safetensors", "modules": ["clip_l.safetensors"]},
    )
    assert act.status_code == 200
    merge_active = client.get("/api/merge/active-model")
    assert merge_active.status_code == 200
    ma = merge_active.json()
    assert ma["engine"] == "native"
    assert ma["has_active_model"] is True
    assert "RealTastic_Pro_V2.safetensors" in (ma["checkpoint_name"] or "")


def test_gallery_streams_from_disk_with_pagination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    png = _make_png_bytes((40, 120, 200))
    saved_ids = []
    for i in range(30):
        item = gallery_store.save_item(
            image_bytes=png,
            recipe={"prompt": f"portrait {i}", "seed": 1000 + i, "width": 832, "height": 1152, "scheduler": "Automatic"},
            engine="native",
        )
        saved_ids.append(item)

    client = TestClient(app)
    p1 = client.get("/api/gallery?limit=24&offset=0")
    assert p1.status_code == 200
    d1 = p1.json()
    assert d1["total"] == 30
    assert len(d1["items"]) == 24

    p2 = client.get("/api/gallery?limit=24&offset=24")
    assert p2.status_code == 200
    d2 = p2.json()
    assert d2["total"] == 30
    assert len(d2["items"]) == 6

    first_url = d1["items"][0]["url"]
    img_res = client.get(first_url)
    assert img_res.status_code == 200
    assert img_res.headers["content-type"].startswith("image/png")
    assert img_res.content == png


@pytest.mark.skipif(not os.path.exists(CHROME), reason="Headless Chrome not installed")
def test_playwright_polish_and_forge_free_ui(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from playwright.sync_api import sync_playwright

    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    (tmp_path / "models" / "checkpoints").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models" / "checkpoints" / "RealTastic_Pro_V2.safetensors").write_bytes(b"ckpt")

    # Save 3 images to disk gallery so Gallery History has items to render when opened
    png = _make_png_bytes((150, 90, 180))
    for i in range(3):
        gallery_store.save_item(
            image_bytes=png,
            recipe={"prompt": f"gallery item {i}", "seed": 500 + i, "width": 832, "height": 1152, "scheduler": "Automatic"},
            engine="native",
        )

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.1)

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=CHROME, headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            console_errors: list[str] = []
            page_errors: list[str] = []
            gallery_requests: list[str] = []

            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on("request", lambda req: gallery_requests.append(req.url) if "/api/gallery" in req.url else None)

            page.route("**/api/civitai/**", lambda r: r.fulfill(status=200, content_type="application/json", body='{"items":[],"metadata":{}}'))
            page.goto(base_url + "/")
            page.wait_for_load_state("networkidle")

            # 1. Zero Forge offline banner / toggle; Plinth Native active by default
            assert page.locator("#forgeOfflineBanner").count() == 0
            assert page.locator("#engineTogglePill").count() == 0
            assert page.locator("#topbarForgeBtn").count() == 0
            assert page.evaluate("state.activeEngine") == "native"

            # 2. No Quick Epoch Compare card
            assert page.locator("#epochCompareCard").count() == 0

            # 3. No Resolution preset pills; Swap button flips 832x1152 <-> 1152x832
            assert page.locator("#genResPills").count() == 0
            assert (page.input_value("#genWidth"), page.input_value("#genHeight")) == ("832", "1152")
            page.click("#genSwapDimsBtn")
            assert (page.input_value("#genWidth"), page.input_value("#genHeight")) == ("1152", "832")
            page.click("#genSwapDimsBtn")
            assert (page.input_value("#genWidth"), page.input_value("#genHeight")) == ("832", "1152")

            # 4. Hires Fix defaults: checked, None, 2, 10, 0.25, 3
            assert page.is_checked("#genEnableHr") is True
            assert page.locator("#genHrFields").is_visible()
            assert page.input_value("#genHrUpscaler") == "None"
            assert page.input_value("#genHrScale") == "2"
            assert page.input_value("#genHrSteps") == "10"
            assert page.input_value("#genHrDenoising") == "0.25"
            assert page.input_value("#genHrCfg") == "3"

            # 5. Scheduler defaults to Automatic
            assert page.input_value("#genSchedulerSelect") == "Automatic"

            # 6. Seed control inside Prompt card + Random resets to -1
            assert page.locator("#genPromptCard #genSeed").count() == 1
            assert page.locator("#genPromptCard #genRandomSeedBtn").count() == 1
            assert page.locator("#genPromptCard #genReuseSeedBtn").count() == 1
            page.fill("#genSeed", "987654")
            page.click("#genRandomSeedBtn")
            assert page.input_value("#genSeed") == "-1"

            # 7. Independent left scroll / sticky right output on 1440x900 desktop
            left_overflow = page.locator(".gen-controls-col").evaluate("el => getComputedStyle(el).overflowY")
            right_pos = page.locator(".gen-output-col").evaluate("el => getComputedStyle(el).position")
            assert left_overflow in ("auto", "scroll")
            assert right_pos == "sticky"

            # 8. Single Generate output keeps ONLY 1 image after 2 consecutive mocked generations
            b64_png = base64.b64encode(png).decode("ascii")
            gen_calls = {"n": 0}

            def _mock_txt2img(route):
                gen_calls["n"] += 1
                seed = 10000 + gen_calls["n"]
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({
                        "images": [b64_png],
                        "parsed_info": {"seed": seed, "all_seeds": [seed], "engine": "native"},
                        "gallery": [{"id": f"g_{seed}", "filename": f"plinth_{seed}.png", "width": 832, "height": 1152, "seed": seed}],
                        "engine": "native",
                    }),
                )

            page.route("**/api/native/txt2img", _mock_txt2img)
            page.fill("#genPrompt", "portrait photo")
            page.click("#genRunBtn")
            page.wait_for_function("document.querySelectorAll('#genGallery .gen-card').length === 1", timeout=10000)
            page.click("#genRunBtn")
            page.wait_for_function("state.genLastSeed === 10002", timeout=10000)
            assert page.locator("#genGallery .gen-card").count() == 1
            assert page.evaluate("state.genGallery.length") == 1

            # 9. Gallery History: zero /api/gallery requests before opening!
            assert len(gallery_requests) == 0
            page.click('button[data-gen-subview="gallery"]')
            page.wait_for_function("document.querySelectorAll('#persGalleryGrid .pers-gallery-card').length === 3", timeout=10000)
            assert len(gallery_requests) >= 1
            lazy_attrs = page.locator("#persGalleryGrid img").first.evaluate("el => [el.loading, el.decoding]")
            assert lazy_attrs == ["lazy", "async"]

            # Switching away from Gallery History clears its DOM grid!
            page.click('button[data-gen-subview="single"]')
            assert page.locator("#persGalleryGrid .pers-gallery-card").count() == 0
            assert page.evaluate("document.getElementById('persGalleryGrid').childElementCount") == 0

            # 10. Visit all 5 top-level tabs with 0 console/page errors
            for mode in ("trainer", "merge", "models", "png-info", "generate"):
                page.click(f'.nav-mode-btn[data-mode="{mode}"]')
                page.wait_for_timeout(150)

            assert console_errors == [], f"Console errors: {console_errors}"
            assert page_errors == [], f"Page errors: {page_errors}"

            browser.close()
    finally:
        server.should_exit = True
        t.join(timeout=5)
