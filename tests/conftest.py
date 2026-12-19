"""Pytest fixtures providing isolated temp workspace and FastAPI TestClient."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.main import app
from app.state import session_secrets


@pytest.fixture()
def temp_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    session_secrets.clear_civitai_key()
    yield tmp_path
    session_secrets.clear_civitai_key()


@pytest.fixture()
def client(temp_workspace: Path) -> TestClient:
    return TestClient(app)


def make_sharp_image_bytes(width: int = 1200, height: int = 1600, seed_color: tuple[int, int, int] = (40, 120, 210)) -> bytes:
    """Create a high-contrast sharp PNG image in memory."""
    img = Image.new("RGB", (width, height), color=(240, 238, 232))
    draw = ImageDraw.Draw(img)
    step = 40
    for y in range(0, height, step):
        for x in range(0, width, step):
            if ((x // step) + (y // step)) % 2 == 0:
                draw.rectangle([x, y, x + step - 4, y + step - 4], fill=seed_color)
    draw.ellipse([width // 4, height // 4, (3 * width) // 4, (3 * height) // 4], outline=(20, 20, 20), width=8)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
