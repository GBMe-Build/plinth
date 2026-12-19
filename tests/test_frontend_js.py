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
