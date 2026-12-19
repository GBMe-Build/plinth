"""Structured per-epoch preview prompt editor: parser/serializer round-trips (Python + JS)
and the Step 4 card UI in a real headless browser."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.services.sample_prompt_codec import (
    parse_sample_prompt_line,
    parse_sample_prompts,
    serialize_sample_prompt,
    serialize_sample_prompts,
)
from app.services.training_plan import build_default_sample_prompts

STATIC_DIR = Path(__file__).resolve().parents[1] / "app" / "static"
NODE = shutil.which("node")
CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")

NEG = "cartoon, anime, 3d render, plastic skin, blurry, deformed, bad anatomy, watermark"

CASES = [
    # commas, weights, Pony score tags, custom negative
    f"holly hendrix, score_9, score_8_up, score_7_up, photo, realistic, (soft light:1.1), portrait --n {NEG} --w 832 --h 1152 --s 24 --l 4.5 --d 1001",
    # custom negative prompt
    "ohwx, portrait --n blurry, low quality, extra fingers --w 1024 --h 1024 --s 30 --l 7 --d 42",
    # missing optional flags
    "ohwx woman, full body shot",
    "ohwx woman, profile --d 7",
    "ohwx woman, cafe --n blurry --w 1152 --h 832",
    # integer CFG, landscape preset, extra Kohya flag preserved
    "ohwx, street, cinematic --n blurry --w 1152 --h 896 --s 20 --l 6 --d 9 --ss euler_a",
    # custom resolution
    "ohwx, wide --n blurry --w 1216 --h 832 --s 24 --l 4.5 --d 1005",
]


@pytest.mark.parametrize("line", CASES)
def test_python_round_trip_is_exact(line: str) -> None:
    assert serialize_sample_prompt(parse_sample_prompt_line(line)) == line


def test_python_parses_fields() -> None:
    e = parse_sample_prompt_line(CASES[0])
    assert e["prompt"].endswith("(soft light:1.1), portrait")
    assert "score_9, score_8_up" in e["prompt"]
    assert e["negative_prompt"] == NEG
    assert (e["width"], e["height"], e["steps"], e["cfg"], e["seed"]) == (832, 1152, 24, 4.5, 1001)
    bare = parse_sample_prompt_line("ohwx woman, full body shot")
    assert bare["prompt"] == "ohwx woman, full body shot"
    assert bare["negative_prompt"] == "" and bare["width"] is None and bare["seed"] is None
    extra = parse_sample_prompt_line(CASES[5])
    assert extra["extra_flags"] == ["--ss euler_a"] and extra["cfg"] == 6.0


def test_python_defaults_round_trip_and_serialize_structured_cards() -> None:
    for goal in ("person", "detail", "style", "pose"):
        prompts = build_default_sample_prompts("holly hendrix", "pony", goal)
        assert serialize_sample_prompts(parse_sample_prompts(prompts)) == prompts
    card = {"prompt": "ohwx, line one\nline two", "negative_prompt": "blurry", "width": 832, "height": 1152,
            "steps": 24, "cfg": 4.0, "seed": 1001}
    assert serialize_sample_prompt(card) == "ohwx, line one line two --n blurry --w 832 --h 1152 --s 24 --l 4 --d 1001"
    assert serialize_sample_prompt({"prompt": "   "}) == ""


def test_suggested_endpoint_and_backward_compatible_save(client: TestClient) -> None:
    slug = client.post("/api/projects", json={"name": "Preview Cards", "trigger_word": "holly hendrix"}).json()["project"]["slug"]
    r = client.get(f"/api/projects/{slug}/sample-prompts/suggested")
    assert r.status_code == 200
    suggested = r.json()["prompts"]
    assert suggested and all("--n " in p and "--d " in p for p in suggested)
    # Saving serialized card lines keeps the existing list[str] project JSON shape.
    edited = serialize_sample_prompts([
        dict(parse_sample_prompt_line(suggested[0]), prompt="holly hendrix, (soft light:1.1), custom"),
    ])
    saved = client.put(f"/api/projects/{slug}/sample-prompts", json={"prompts": edited})
    assert saved.status_code == 200 and saved.json()["prompts"] == edited
    proj = client.get(f"/api/projects/{slug}").json()["project"]
    assert proj["sample_prompts"] == edited
    # Zero prompts can be saved too.
    assert client.put(f"/api/projects/{slug}/sample-prompts", json={"prompts": []}).json()["prompts"] == []


def _js_codec_source() -> str:
    src = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    start = src.index("const SAMPLE_RES_PRESETS")
    end = src.index("function escAttr")
    return src[start:end]


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_js_parser_and_serializer_match_python(tmp_path: Path) -> None:
    script = tmp_path / "codec.js"
    script.write_text(
        _js_codec_source()
        + "\nconst lines = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
        + "const parsed = parseSamplePrompts(lines);\n"
        + "console.log(JSON.stringify({parsed, serialized: parsed.map(serializeSamplePrompt), "
        + "fromCards: serializeSamplePrompt({prompt: 'ohwx, a\\nb', negative_prompt: ' blurry ', width: 832, height: 1152, steps: 24, cfg: 4.5, seed: null, extra_flags: []})}));\n",
        encoding="utf-8",
    )
    out = subprocess.run([NODE, str(script)], input=json.dumps(CASES), capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    data = json.loads(out.stdout)
    assert data["serialized"] == CASES
    assert data["parsed"] == [parse_sample_prompt_line(c) for c in CASES]
    assert data["fromCards"] == "ohwx, a b --n blurry --w 832 --h 1152 --s 24 --l 4.5"


def test_step4_html_has_no_raw_prompt_textarea() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="samplePromptsTextarea"' not in html
    assert 'id="samplePromptCards"' in html
    assert 'id="addSamplePromptBtn"' in html and 'id="resetSuggestedPromptsBtn"' in html
    assert "samplePromptsTextarea" not in (STATIC_DIR / "app.js").read_text(encoding="utf-8")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def live_server(tmp_path: Path):
    try:
        import uvicorn
    except ImportError:  # pragma: no cover
        pytest.skip("uvicorn not installed")
    port = _free_port()
    env = dict(os.environ, STUDIO_WORKSPACE_ROOT=str(tmp_path))
    proc = subprocess.Popen(
        [str(Path(__file__).resolve().parents[1] / ".venv" / "bin" / "python"), "-m", "uvicorn", "app.main:app",
         "--port", str(port), "--log-level", "warning"],
        cwd=str(Path(__file__).resolve().parents[1]), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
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
def test_browser_sample_prompt_cards(live_server: str) -> None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:  # pragma: no cover
        pytest.skip("playwright not installed")

    import urllib.request

    def post(path, body):
        req = urllib.request.Request(live_server + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req).read())

    slug = post("/api/projects", {"name": "Card UI", "trigger_word": "holly hendrix"})["project"]["slug"]

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, headless=True)
        page = browser.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(live_server + "/")
        page.wait_for_load_state("networkidle")
        page.evaluate(
            "async (slug) => { const r = await api('/api/projects/' + slug); state.project = r.project; document.querySelector('.nav-mode-btn[data-mode=trainer]').click(); goToStep(4); }",
            slug,
        )
        page.wait_for_selector("#samplePromptCards .sample-prompt-card")
        cards = page.locator("#samplePromptCards .sample-prompt-card")
        assert cards.count() == 1  # single default preview prompt
        # No raw Kohya flags visible anywhere in the card text.
        text = page.locator("#samplePromptCards").inner_text()
        for flag in ("--n", "--w", "--h", "--s", "--l", "--d"):
            assert flag not in text
        first = cards.nth(0)
        assert "--" not in first.locator(".sp-prompt").input_value()
        assert first.locator(".sp-steps").input_value() == "24"
        assert first.locator(".sp-cfg").input_value() == "4.5"
        assert first.locator(".sp-seed").input_value() == "1001"
        assert first.locator(".sp-res").input_value() == "0"

        # Edit first card: prompt, custom resolution, steps, cfg, seed, negative.
        first.locator(".sp-prompt").fill("holly hendrix, score_9, (soft light:1.1), portrait")
        first.locator(".sp-res").select_option("custom")
        assert first.locator(".sample-custom-res").is_visible()
        first.locator(".sp-w").fill("1216")
        first.locator(".sp-h").fill("832")
        first.locator(".sp-steps").fill("30")
        first.locator(".sp-cfg").fill("5.5")
        first.locator(".sp-seed").fill("2002")
        first.locator(".sample-neg > summary").click()
        first.locator(".sp-neg").fill("blurry, low quality")

        # Add a card with incremented seed, remove the last original card.
        page.click("#addSamplePromptBtn")
        assert cards.count() == 2
        assert cards.nth(1).locator(".sp-seed").input_value() == "2003"
        page.click("#addSamplePromptBtn")
        assert cards.count() == 3
        cards.nth(2).locator('[data-action="remove"]').click()
        assert cards.count() == 2

        page.click("#savePromptsBtn")
        page.wait_for_timeout(500)
        proj = json.loads(urllib.request.urlopen(f"{live_server}/api/projects/{slug}").read())["project"]
        saved = proj["sample_prompts"]
        assert saved[0] == "holly hendrix, score_9, (soft light:1.1), portrait --n blurry, low quality --w 1216 --h 832 --s 30 --l 5.5 --d 2002"
        assert len(saved) == 2 and saved[-1].endswith("--d 2003")

        # Reload: saved lines come back as structured cards, custom resolution preserved.
        page.reload()
        page.wait_for_load_state("networkidle")
        page.evaluate(
            "async (slug) => { const r = await api('/api/projects/' + slug); state.project = r.project; document.querySelector('.nav-mode-btn[data-mode=trainer]').click(); goToStep(4); }",
            slug,
        )
        page.wait_for_selector("#samplePromptCards .sample-prompt-card")
        first = cards.nth(0)
        assert first.locator(".sp-res").input_value() == "custom"
        assert first.locator(".sp-w").input_value() == "1216"
        assert first.locator(".sp-seed").input_value() == "2002"

        # Start Training sends the serialized Kohya lines.
        page.click("#startTrainingBtn")
        page.wait_for_timeout(1500)
        proj = json.loads(urllib.request.urlopen(f"{live_server}/api/projects/{slug}").read())["project"]
        assert proj["sample_prompts"] == saved

        # Reset Suggested restores Plinth's suggestions.
        page.click("#resetSuggestedPromptsBtn")
        page.wait_for_timeout(500)
        assert cards.count() == 1  # single default preview prompt
        assert cards.nth(0).locator(".sp-seed").input_value() == "1001"
        assert cards.nth(0).locator(".sp-res").input_value() == "0"

        # Remove every card -> allowed, saves zero prompts.
        while cards.count():
            cards.nth(0).locator('[data-action="remove"]').click()
        assert page.locator(".sample-prompt-empty").is_visible()
        page.click("#savePromptsBtn")
        page.wait_for_timeout(500)
        proj = json.loads(urllib.request.urlopen(f"{live_server}/api/projects/{slug}").read())["project"]
        assert proj["sample_prompts"] == []
        assert not errors, errors
        browser.close()
