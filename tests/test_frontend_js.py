"""Guard that the frontend JavaScript parses, so page-load event wiring runs.

A syntax error in app.js stops the whole script from executing, which leaves
every button (including the Civitai "Use Key" / "Clear" buttons) dead.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

STATIC_DIR = Path(__file__).resolve().parents[1] / "app" / "static"
NODE = shutil.which("node")


def test_app_js_has_no_raw_newline_in_string_literals() -> None:
    src = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    for call in (".join(", ".split("):
        for quote in ('"', "'"):
            broken = call + quote + "\n"
            assert broken not in src, f"Unterminated string literal after {call}{quote} in app.js"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_app_js_parses_with_node() -> None:
    result = subprocess.run(
        [NODE, "--check", str(STATIC_DIR / "app.js")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_served_app_js_matches_disk_and_wires_key_buttons(client: TestClient) -> None:
    res = client.get("/static/app.js")
    assert res.status_code == 200
    body = res.text
    assert body == (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert '$("saveKeyBtn").onclick' in body
    assert '$("clearKeyBtn").onclick' in body
    assert 'document.addEventListener("DOMContentLoaded", init)' in body

    html = client.get("/").text
    for element_id in ("civitaiApiKey", "saveKeyBtn", "clearKeyBtn", "civitaiKeyBadge"):
        assert f'id="{element_id}"' in html


def test_civitai_key_session_roundtrip_stays_in_memory(client: TestClient, temp_workspace: Path) -> None:
    dummy = "dummy-unit-key-abc"
    r = client.post("/api/session/civitai-key", json={"api_key": dummy})
    assert r.status_code == 200 and r.json()["has_key"] is True
    assert client.get("/api/session/civitai-key/status").json()["has_key"] is True
    r = client.delete("/api/session/civitai-key")
    assert r.status_code == 200 and r.json()["has_key"] is False
    for path in temp_workspace.rglob("*"):
        if path.is_file():
            assert dummy not in path.read_text(encoding="utf-8", errors="ignore")


def test_cropper_prev_next_controls_present(client: TestClient) -> None:
    html = client.get("/").text
    for element_id in ("cropPrevBtn", "cropNextBtn", "cropperCounter", "cropperNav"):
        assert f'id="{element_id}"' in html
    assert "← Previous" in html
    assert "Next →" in html
    # Existing cropper controls are still there
    for element_id in ("perImageFlipBtn", "resetCropBtn", "applyCropsBtn", "cropZoomSlider"):
        assert f'id="{element_id}"' in html


def test_cropper_prev_next_wiring_switches_instantly_and_saves_in_background(client: TestClient) -> None:
    js = client.get("/static/app.js").text
    assert '$("cropPrevBtn").onclick = () => stepCropper(-1);' in js
    assert '$("cropNextBtn").onclick = () => stepCropper(1);' in js
    step_body = js.split("function stepCropper(", 1)[1].split("\n}\n", 1)[0]
    assert "queueCropSave(current);" in step_body
    assert "await " not in step_body
    assert "state.selectedImageId = target.id;" in step_body
    assert "queueCropSave(img)" in js.split("async function saveSingleCrop(", 1)[1].split("\n}\n", 1)[0]
    assert 'method: "PUT"' in js.split("function drainCropSaveQueue(", 1)[1].split("\n}\n", 1)[0]
    assert "await flushPendingCropSaves();" in js.split("async function applyAllCrops(", 1)[1]
    # Keyboard arrows, ignoring typing in form fields
    assert 'e.key !== "ArrowLeft" && e.key !== "ArrowRight"' in js
    assert '["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName)' in js
    # Boundary disabling
    nav_body = js.split("function updateCropperNav(", 1)[1].split("\n}\n", 1)[0]
    assert '$("cropPrevBtn").disabled = idx <= 0;' in nav_body
    assert '$("cropNextBtn").disabled = idx >= images.length - 1;' in nav_body


def test_plinth_branding_nav_and_ui_controls(client: TestClient) -> None:
    html = client.get("/").text
    css = client.get("/static/styles.css").text
    js = client.get("/static/app.js").text

    assert "<title>Plinth</title>" in html
    assert '<div class="brand-title">Plinth</div>' in html

    # Exact top-bar navigation order: Generate | LoRA Trainer | Merge | Models | PNG Info (Forge-free)
    gen_pos = html.index('data-mode="generate">Generate</button>')
    trainer_pos = html.index('data-mode="trainer">LoRA Trainer</button>')
    merge_pos = html.index('data-mode="merge">Merge</button>')
    models_pos = html.index('data-mode="models">Models</button>')
    png_pos = html.index('data-mode="png-info">PNG Info</button>')
    assert gen_pos < trainer_pos < merge_pos < models_pos < png_pos
    assert 'id="topbarForgeBtn"' not in html

    # Cropper upgrades
    for el_id in (
        "autoMatchOrientationsBtn",
        "keepFullResToggle",
        "applyCropsProgressWrap",
        "applyCropsProgressBar",
    ):
        assert f'id="{el_id}"' in html

    # Generate, Hires Fix, Quick Epoch Compare, PNG Info
    for el_id in (
        "genModelSelect",
        "genLoraSelect",
        "genActiveLoras",
        "genSamplerSelect",
        "genSchedulerSelect",
        "genEnableHr",
        "genHrUpscaler",
        "genHrSteps",
        "genHrDenoising",
        "genHrScale",
        "genSwapDimsBtn",
        "pngInfoDropZone",
        "pngInfoSendToGenBtn",
    ):
        assert f'id="{el_id}"' in html

    # Log drawer upgrades: crisp white bg + black text, Copy Log, Jump to Latest, smart auto-follow
    assert "background: #FFFFFF !important;" in css
    assert "color: #111827 !important;" in css
    assert 'id="copyLogBtn"' in html
    assert 'id="jumpToLatestLogBtn"' in html
    assert "state.logAutoFollow" in js

    # Incremental sample gallery (no flashing innerHTML rebuild on every poll)
    assert "function renderSampleGalleryIncremental(" in js
    assert "data-sample-key" in js

    # Prompt keyboard shortcuts
    assert "function adjustPromptWeight(" in js
    assert 'e.key === "ArrowUp" || e.key === "ArrowDown"' in js
    assert 'e.key === "Enter"' in js
