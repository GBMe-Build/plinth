"""Tests for the 8 Plinth UI parity fixes (upload progress, 1 default preview prompt,
Forge parity, Hires CFG, caption inspector nav, tags-only captions, training lightbox,
Generate resolution pills)."""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from app.main import build_post_hires_img2img_payload, normalize_txt2img_overrides
from app.services.captions import assemble_caption
from app.services.png_info import parse_a1111_parameters
from app.services.training_plan import build_default_sample_prompts

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
CHROME = None
for cand in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
    import shutil

    CHROME = shutil.which(cand)
    if CHROME:
        break


def _js() -> str:
    return (STATIC / "app.js").read_text(encoding="utf-8")


def _html() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


# ---------------------------------------------------------------- #2 default preview prompt
@pytest.mark.parametrize("goal", ["person", "detail", "style", "pose"])
@pytest.mark.parametrize("family", ["pony", "sdxl"])
def test_default_preview_prompt_is_single_clean_prompt(goal: str, family: str) -> None:
    prompts = build_default_sample_prompts("ohwx woman", family, goal)
    assert len(prompts) == (3 if goal == "person" else 1)
    p = prompts[0]
    assert p.startswith("ohwx woman, ")
    if family == "pony":
        assert p.startswith("ohwx woman, score_9, score_8_up, score_7_up, photo, realistic")
    else:
        assert "score_9" not in p
    assert "--d 1001" in p


def test_new_project_and_suggested_endpoint_default_to_one_prompt(client: TestClient) -> None:
    slug = client.post("/api/projects", json={"name": "One Prompt", "trigger_word": "ohwx"}).json()["project"]["slug"]
    proj = client.get(f"/api/projects/{slug}").json()["project"]
    assert len(proj["sample_prompts"]) == 3
    suggested = client.get(f"/api/projects/{slug}/sample-prompts/suggested").json()["prompts"]
    assert len(suggested) == 3


# ---------------------------------------------------------------- #3 Forge parity (backend)
def test_txt2img_keeps_non_64_sizes_rounded_to_8_only() -> None:
    body = normalize_txt2img_overrides({"width": 800, "height": 1200, "enable_hr": False})
    assert (body["width"], body["height"]) == (800, 1200)
    body = normalize_txt2img_overrides({"width": 721, "height": 1280})
    assert (body["width"], body["height"]) == (720, 1280)


def test_txt2img_hr_cfg_only_forwarded_when_positive_and_hires_on() -> None:
    assert normalize_txt2img_overrides({"enable_hr": True, "hr_cfg": 5})["hr_cfg"] == 5.0
    assert "hr_cfg" not in normalize_txt2img_overrides({"enable_hr": True, "hr_cfg": 0})
    assert "hr_cfg" not in normalize_txt2img_overrides({"enable_hr": True, "hr_cfg": None})
    assert "hr_cfg" not in normalize_txt2img_overrides({"enable_hr": False, "hr_cfg": 5})


def test_txt2img_endpoint_forwards_zero_hires_steps_and_size(client: TestClient) -> None:
    sent: list[dict[str, Any]] = []

    async def _request(method: str, url: str, json: Any = None) -> MagicMock:
        sent.append(json)
        resp = MagicMock()
        resp.status_code = 200
        resp.text = ""
        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="PNG")
        import base64

        resp.json.return_value = {"images": [base64.b64encode(buf.getvalue()).decode()], "info": "{}"}
        return resp

    async def fake_forge(method: str, url: str, json_body: Any = None, timeout: float = 0) -> dict[str, Any]:
        return await _async(json_body, sent)

    with patch("app.main.forge_request", side_effect=fake_forge):
        res = client.post(
            "/api/forge/txt2img",
            json={
                "prompt": "ohwx <lora:holly:0.8>",
                "width": 800,
                "height": 1200,
                "enable_hr": True,
                "hr_second_pass_steps": 0,
                "hr_cfg": 4.5,
                "hr_additional_modules": ["Use same choices"],
            },
        )
    assert res.status_code == 200, res.text
    assert sent, "Forge was not called"
    body = sent[-1]
    assert body["hr_second_pass_steps"] == 0
    assert (body["width"], body["height"]) == (800, 1200)
    assert body["hr_cfg"] == 4.5


async def _async(body: Any, sent: list) -> dict[str, Any]:
    import base64

    sent.append(body)
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, format="PNG")
    return {"images": [base64.b64encode(buf.getvalue()).decode()], "info": "{}"}


def test_frontend_generate_payload_parity_hooks() -> None:
    js = _js()
    payload_fn = js[js.index("function readGeneratePayload("):js.index("function readSeedInput(")]
    assert "snapTo64(" not in payload_fn
    assert "snapGenDim($(\"genWidth\").value" in payload_fn
    assert "numberOr($(\"genHrSteps\").value, 0)" in payload_fn
    assert "|| 12" not in payload_fn
    assert "denoising_strength = numberOr(" in payload_fn
    assert "payload.hr_cfg = hrCfg" in payload_fn
    lora_fn = js[js.index("function buildEffectivePrompt("):js.index("function readHrCfgInput(")]
    assert 'prompt + " " + tag' in lora_fn
    assert '", " + tag' not in lora_fn


# ---------------------------------------------------------------- #4 Hires CFG
def test_post_hires_uses_hr_cfg_when_set_else_base_cfg() -> None:
    import base64

    buf = io.BytesIO()
    Image.new("RGB", (832, 1152)).save(buf, format="PNG")
    img = base64.b64encode(buf.getvalue()).decode()
    base = {"image": img, "width": 832, "height": 1152, "hr_scale": 1.5, "params": {"cfg_scale": 6.5, "steps": 28}}
    payload, _, _ = build_post_hires_img2img_payload({**base, "hr_cfg": 4})
    assert payload["cfg_scale"] == 4
    assert "hr_cfg" not in payload
    payload, _, _ = build_post_hires_img2img_payload({**base, "hr_cfg": 0})
    assert payload["cfg_scale"] == 6.5
    payload, _, _ = build_post_hires_img2img_payload({**base, "params": {"cfg_scale": 6.5, "hr_cfg": 3.5}})
    assert payload["cfg_scale"] == 3.5
    payload, _, _ = build_post_hires_img2img_payload(base)
    assert payload["cfg_scale"] == 6.5


def test_png_info_parses_hires_cfg_scale() -> None:
    raw = (
        "ohwx woman, portrait <lora:holly:0.8>\nNegative prompt: blurry\n"
        "Steps: 28, Sampler: Euler a, CFG scale: 6.5, Seed: 1, Size: 832x1152, "
        "Denoising strength: 0.35, Hires upscale: 1.5, Hires steps: 12, Hires upscaler: None, Hires CFG Scale: 4.5"
    )
    p = parse_a1111_parameters(raw)
    assert p["hr_cfg"] == 4.5
    assert "Hires CFG Scale" not in p["extra"]
    assert parse_a1111_parameters(raw.replace("Hires CFG Scale", "Hires CFG"))["hr_cfg"] == 4.5
    assert parse_a1111_parameters("Steps: 20, Sampler: Euler a, Size: 512x512")["hr_cfg"] is None


def test_png_info_upload_returns_hr_cfg(client: TestClient) -> None:
    info = PngInfo()
    info.add_text(
        "parameters",
        "portrait\nSteps: 28, Sampler: Euler a, CFG scale: 6, Seed: 5, Size: 832x1152, Hires upscale: 1.5, Hires CFG Scale: 3",
    )
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, format="PNG", pnginfo=info)
    res = client.post("/api/forge/png-info", files={"file": ("x.png", buf.getvalue(), "image/png")})
    assert res.status_code == 200, res.text
    assert res.json()["parsed"]["hr_cfg"] == 3


def test_frontend_hr_cfg_wiring() -> None:
    html, js = _html(), _js()
    assert 'id="genHrCfg"' in html and 'placeholder="Same as CFG"' in html
    assert "hr_cfg: hrCfg > 0 ? hrCfg : null" in js
    assert '$("genHrCfg").value = p.hr_cfg' in js


# ---------------------------------------------------------------- #6 tags-only captions
def test_assemble_caption_tags_only_drops_plain_english() -> None:
    sentence = "standing near a window, looking over shoulder, soft light"
    tags = ["1girl", "solo", "window"]
    full = assemble_caption("ohwx", "pony", sentence, tags, "rating_safe", True)
    assert "looking over shoulder" in full
    tags_only = assemble_caption("ohwx", "pony", sentence, tags, "rating_safe", True, tags_only=True)
    assert tags_only == "ohwx, score_9, score_8_up, score_7_up, photo, realistic, rating_safe, 1girl, solo, window"
    sdxl = assemble_caption("ohwx", "sdxl", sentence, tags, tags_only=True)
    assert sdxl == "ohwx, 1girl, solo, window"


def test_joycaption_worker_tags_only_skips_sentence(tmp_path: Path) -> None:
    img = tmp_path / "a.png"
    Image.new("RGB", (32, 32)).save(img)
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps([{"id": "a", "path": str(img), "filename": "a.png"}]))
    worker = ROOT / "app" / "services" / "joycaption_worker.py"
    out = subprocess.run(
        [sys.executable, str(worker), "--manifest", str(manifest), "--mock", "--tags-only"],
        capture_output=True, text=True, check=True,
    ).stdout
    events = [json.loads(l) for l in out.splitlines() if l.strip()]
    result = next(e for e in events if e["type"] == "result")
    assert result["sentence"] == ""
    assert result["tags"]
    src = worker.read_text()
    assert "if tags_only:\n                sentence = \"\"" in src


def _project_with_crops(client: TestClient) -> str:
    from tests.conftest import make_sharp_image_bytes

    slug = client.post("/api/projects", json={"name": "Tags Only", "trigger_word": "ohwx"}).json()["project"]["slug"]
    files = [("files", (f"p{i}.png", make_sharp_image_bytes(seed_color=(30 * i, 90, 200 - 20 * i)), "image/png")) for i in range(1, 3)]
    assert client.post(f"/api/projects/{slug}/images", files=files).status_code == 200
    imgs = client.get(f"/api/projects/{slug}").json()["project"]["images"]
    crops = [{"image_id": i["id"], "x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0, "target_width": 832, "target_height": 1152} for i in imgs]
    assert client.post(f"/api/projects/{slug}/crop", json={"crops": crops}).status_code == 200
    return slug


def _wait_captions(client: TestClient, slug: str) -> None:
    for _ in range(100):
        st = client.get(f"/api/projects/{slug}/captions/status").json()
        if st["status"] in ("completed", "error"):
            assert st["status"] == "completed", st
            return
        time.sleep(0.1)
    raise AssertionError("caption job did not finish")


def test_tags_only_mode_persists_and_rebuilds_existing_captions(client: TestClient) -> None:
    slug = _project_with_crops(client)
    r = client.post(f"/api/projects/{slug}/captions/generate", json={"mock_mode": True})
    assert r.status_code == 200, r.text
    _wait_captions(client, slug)
    imgs = client.get(f"/api/projects/{slug}").json()["project"]["images"]
    cropped = [i for i in imgs if i.get("cropped")]
    assert cropped and all("softly lit indoor setting" in i["caption_raw"] for i in cropped)

    res = client.put(f"/api/projects/{slug}/captions/mode", json={"tags_only": True}).json()
    assert res["tags_only_captions"] is True and res["rebuilt_count"] == len(cropped)
    proj = client.get(f"/api/projects/{slug}").json()["project"]
    assert proj["tags_only_captions"] is True
    for i in proj["images"]:
        if i.get("cropped"):
            assert "softly lit indoor setting" not in i["caption_raw"]
            assert i["caption_raw"].startswith("ohwx, ")
            assert "1girl" in i["caption_raw"]

    # Flip back: stored sentence is restored without re-running JoyCaption.
    res = client.put(f"/api/projects/{slug}/captions/mode", json={"tags_only": False}).json()
    assert res["tags_only_captions"] is False
    proj = client.get(f"/api/projects/{slug}").json()["project"]
    assert all("softly lit indoor setting" in i["caption_raw"] for i in proj["images"] if i.get("cropped"))

    # Generating with tags_only persists the setting and writes tags-only captions.
    r = client.post(f"/api/projects/{slug}/captions/generate", json={"mock_mode": True, "tags_only": True})
    assert r.status_code == 200
    _wait_captions(client, slug)
    proj = client.get(f"/api/projects/{slug}").json()["project"]
    assert proj["tags_only_captions"] is True
    for i in proj["images"]:
        if i.get("cropped"):
            assert "softly lit indoor setting" not in i["caption_raw"]
            assert i["caption_sentence"] == ""


# ---------------------------------------------------------------- #1, #5, #7, #8 UI elements
def test_frontend_elements_for_progress_nav_lightbox_and_pills() -> None:
    html, js = _html(), _js()
    for pid in ("photoUploadProgress", "zipImportProgress", "pngInfoUploadProgress"):
        assert f'id="{pid}Wrap"' in html and f'id="{pid}Bar"' in html
    assert "xhr.upload.onprogress" in js
    assert 'document.querySelectorAll("#step-2 .preset-chips .chip")' in js
    assert 'document.querySelectorAll(".preset-chips .chip")' not in js
    assert 'id="captionPrevBtn"' in html and 'id="captionNextBtn"' in html and 'id="captionNavCounter"' in html
    assert "stepCaptionInspector(" in js and "saveCaptionInspectorEdits({ silent: true })" in js
    assert 'id="tagsOnlyCaptionsToggle"' in html and "Tags only" in html
    assert 'openLightbox("training"' in js and 'source === "training"' in js


# ---------------------------------------------------------------- browser smoke
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def live_server(tmp_path: Path):
    port = _free_port()
    env = dict(os.environ, STUDIO_WORKSPACE_ROOT=str(tmp_path))
    proc = subprocess.Popen(
        [str(ROOT / ".venv" / "bin" / "python"), "-m", "uvicorn", "app.main:app", "--port", str(port), "--log-level", "warning"],
        cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    import urllib.request

    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1).read()
            break
        except Exception:
            time.sleep(0.1)
    yield f"http://127.0.0.1:{port}"
    proc.terminate()
    proc.wait(timeout=10)


@pytest.mark.skipif(CHROME is None, reason="Chrome not installed")
def test_browser_smoke_new_ui(live_server: str) -> None:
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    import urllib.request

    def post(path, body):
        req = urllib.request.Request(live_server + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read())

    slug = post("/api/projects", {"name": "Smoke UI", "trigger_word": "ohwx"})["project"]["slug"]

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(live_server + "/")
        page.wait_for_load_state("networkidle")

        # #8 portrait/landscape swap button (resolution pills replaced by swap)
        page.evaluate("setWorkspaceMode('generate')")
        assert page.locator("#genResPills").count() == 0
        assert (page.input_value("#genWidth"), page.input_value("#genHeight")) == ("832", "1152")
        page.click("#genSwapDimsBtn")
        assert (page.input_value("#genWidth"), page.input_value("#genHeight")) == ("1152", "832")
        page.click("#genSwapDimsBtn")
        assert (page.input_value("#genWidth"), page.input_value("#genHeight")) == ("832", "1152")
        page.fill("#genWidth", "800")
        page.fill("#genHeight", "1200")
        page.dispatch_event("#genWidth", "change")
        payload = page.evaluate("readGeneratePayload()")
        assert (payload["width"], payload["height"]) == (800, 1200)
        page.evaluate("state.genLoras = [{name: 'holly', weight: 0.8}]")
        page.fill("#genPrompt", "ohwx woman, portrait")
        assert page.evaluate("readGeneratePayload().prompt") == "ohwx woman, portrait <lora:holly:0.8>"
        page.evaluate("state.genLoras = []")

        # #3/#4 hires steps 0 preserved, hr_cfg sent only when > 0
        page.check("#genEnableHr")
        page.fill("#genHrSteps", "0")
        page.fill("#genHrCfg", "")
        assert page.evaluate("readGeneratePayload().hr_second_pass_steps") == 0
        assert "hr_cfg" not in page.evaluate("readGeneratePayload()")
        assert page.locator("#genHrCfg").is_visible()
        page.fill("#genHrCfg", "4.5")
        assert page.evaluate("readGeneratePayload().hr_cfg") == 4.5
        page.uncheck("#genEnableHr")
        off = page.evaluate("readGeneratePayload()")
        assert "hr_cfg" not in off and "hr_second_pass_steps" not in off

        # trainer step 3 / 4
        page.evaluate(
            "async (slug) => { const r = await api('/api/projects/' + slug); state.project = r.project; setWorkspaceMode('trainer'); goToStep(3); }",
            slug,
        )
        assert page.locator("#tagsOnlyCaptionsToggle").count() == 1
        assert page.locator("#captionPrevBtn").count() == 1 and page.locator("#captionNextBtn").count() == 1

        # #1 upload progress via real upload
        page.evaluate("goToStep(2)")
        from tests.conftest import make_sharp_image_bytes

        page.set_input_files("#photoUploadInput", [
            {"name": "a.png", "mimeType": "image/png", "buffer": make_sharp_image_bytes()},
            {"name": "b.png", "mimeType": "image/png", "buffer": make_sharp_image_bytes(seed_color=(200, 40, 40))},
        ])
        page.wait_for_function("state.project && state.project.images.length >= 2", timeout=15000)
        page.wait_for_selector("#photoUploadProgressWrap", state="hidden")

        # crop then caption inspector nav
        cropped = page.evaluate(
            "async (slug) => { const p = (await api('/api/projects/' + slug)).project; const crops = p.images.map((i) => ({image_id: i.id, x: 0, y: 0, w: 1, h: 1, target_width: 832, target_height: 1152})); const r = await api('/api/projects/' + slug + '/crop', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({crops})}); await loadProject(slug); return r; }",
            slug,
        )
        assert cropped is not None
        page.evaluate(
            "async (slug) => { await api('/api/projects/' + slug + '/captions/generate', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({mock_mode: true})}); }",
            slug,
        )
        page.wait_for_timeout(2500)
        page.evaluate("async (slug) => { await loadProject(slug); goToStep(3); }", slug)
        page.wait_for_selector("#captionInspectorBody:not(.hidden)")
        assert page.inner_text("#captionNavCounter").strip() == "1 / 2"
        assert "softly lit indoor setting" in page.input_value("#captionRawInput")
        # edit then Next -> auto-saved
        page.fill("#captionRawInput", "ohwx, custom edited caption")
        page.click("#captionNextBtn")
        page.wait_for_function("document.getElementById('captionNavCounter').textContent.trim() === '2 / 2'")
        proj = json.loads(urllib.request.urlopen(f"{live_server}/api/projects/{slug}").read())["project"]
        assert any(i.get("caption_raw") == "ohwx, custom edited caption" for i in proj["images"])
        page.click("#captionPrevBtn")
        page.wait_for_function("document.getElementById('captionNavCounter').textContent.trim() === '1 / 2'")
        assert page.input_value("#captionRawInput") == "ohwx, custom edited caption"
        page.keyboard.press("ArrowRight")
        page.wait_for_function("document.getElementById('captionNavCounter').textContent.trim() === '2 / 2'")

        # #6 tags-only toggle rebuilds existing captions
        page.check("#tagsOnlyCaptionsToggle")
        page.wait_for_timeout(800)
        proj = json.loads(urllib.request.urlopen(f"{live_server}/api/projects/{slug}").read())["project"]
        assert proj["tags_only_captions"] is True
        assert all("softly lit indoor setting" not in (i.get("caption_raw") or "") for i in proj["images"])

        # #7 training preview lightbox
        page.evaluate(
            """() => {
              goToStep(4);
              const g = document.getElementById('samplesGrid');
              g.innerHTML = '';
              ['one.png', 'two.png'].forEach((n) => {
                const c = document.createElement('div');
                c.className = 'sample-card'; c.dataset.filename = n;
                c.onclick = () => openLightbox('training', trainingSampleCards().indexOf(c));
                const im = document.createElement('img');
                im.src = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
                c.appendChild(im); g.appendChild(c);
              });
            }"""
        )
        # Training status polling may rebuild the grid; dispatch the click directly.
        page.evaluate("document.querySelector('#samplesGrid .sample-card').click()")
        page.wait_for_selector("#imageLightbox:not(.hidden)")
        assert "one.png" in page.inner_text("#lightboxLabel")
        assert page.locator("#lightboxHiresBtn").is_hidden()
        page.click("#lightboxNextBtn")
        assert "two.png" in page.inner_text("#lightboxLabel")
        page.keyboard.press("Escape")
        page.wait_for_selector("#imageLightbox", state="hidden")

        assert not errors, errors
        browser.close()
