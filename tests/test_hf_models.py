"""Targeted tests for Hugging Face downloads & Recommended Upscalers catalog."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.model_manager import (
    RECOMMENDED_UPSCALERS,
    ModelManager,
    get_recommended_upscalers,
    normalize_huggingface_download,
)


def _make_valid_safetensors_bytes() -> bytes:
    header = json.dumps({"__metadata__": {"format": "pt"}}).encode("utf-8")
    return struct.pack("<Q", len(header)) + header


# ---------------------------------------------------------------------------
# 1. Hugging Face URL & Repo Normalization
# ---------------------------------------------------------------------------


def test_normalize_hf_blob_and_resolve_urls() -> None:
    res_blob = normalize_huggingface_download(
        url="https://huggingface.co/Kim2091/UltraSharp/blob/main/4x-UltraSharp.pth?download=true"
    )
    assert res_blob["download_url"] == "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth"
    assert res_blob["repo_id"] == "Kim2091/UltraSharp"
    assert res_blob["revision"] == "main"
    assert res_blob["filename"] == "4x-UltraSharp.pth"

    res_hf_short = normalize_huggingface_download(
        url="https://hf.co/Phips/4xRealWebPhoto_v4_dat2/resolve/main/4xRealWebPhoto_v4_dat2.safetensors"
    )
    assert (
        res_hf_short["download_url"]
        == "https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2/resolve/main/4xRealWebPhoto_v4_dat2.safetensors"
    )
    assert res_hf_short["filename"] == "4xRealWebPhoto_v4_dat2.safetensors"

    res_nested = normalize_huggingface_download(
        repo_id="uwg/upscaler",
        filename="ESRGAN/4x-UltraSharp.pth",
        revision="main",
    )
    assert res_nested["download_url"] == "https://huggingface.co/uwg/upscaler/resolve/main/ESRGAN/4x-UltraSharp.pth"
    assert res_nested["filename"] == "4x-UltraSharp.pth"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"url": "http://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth"},
        {"url": "https://evil.example.com/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth"},
        {"url": "https://huggingface.co/Kim2091/UltraSharp"},
        {"url": "https://huggingface.co/Kim2091/UltraSharp/tree/main"},
        {"url": "https://huggingface.co/Kim2091/UltraSharp/resolve/main/../../etc/passwd"},
        {"repo_id": "invalid_repo_no_slash", "filename": "model.safetensors"},
        {"repo_id": "owner/repo", "filename": "../secret.pth"},
        {},
    ],
)
def test_normalize_hf_rejects_invalid_inputs(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        normalize_huggingface_download(**kwargs)


# ---------------------------------------------------------------------------
# 2. Hugging Face Download Execution, Token Scoping & .pth Preservation
# ---------------------------------------------------------------------------


def test_hf_download_pth_and_token_stripped_cross_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))

    seen_auth: list[tuple[str, str | None]] = []
    payload = b"PK\x03\x04FAKE_TORCH_PTH_WEIGHTS" * 64

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append((request.url.host or "", request.headers.get("authorization")))
        if request.url.host == "huggingface.co":
            return httpx.Response(
                302,
                headers={"Location": "https://cdn-lfs.example.net/blobs/ultrasharp.pth"},
            )
        return httpx.Response(
            200,
            content=payload,
            headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(len(payload)),
            },
        )

    transport = httpx.MockTransport(handler)
    mgr = ModelManager(
        disk_headroom_bytes=0,
        http_client_factory=lambda: httpx.Client(transport=transport),
    )

    secret_token = "hf_super_secret_test_token_12345"
    job = mgr.start_huggingface_download(
        url="https://huggingface.co/Kim2091/UltraSharp/blob/main/4x-UltraSharp.pth",
        category="upscalers",
        hf_token=secret_token,
        run_sync=True,
    )

    assert job["status"] == "completed"
    assert job["filename"] == "4x-UltraSharp.pth"
    assert job["source"] == "huggingface"
    assert job["hf_repo_id"] == "Kim2091/UltraSharp"
    assert "hf_token" not in job
    assert secret_token not in json.dumps(job)

    saved = tmp_path / "models" / "upscalers" / "4x-UltraSharp.pth"
    assert saved.is_file()
    assert saved.read_bytes() == payload

    # Auth sent to huggingface.co, stripped on cross-host redirect to CDN
    assert ("huggingface.co", f"Bearer {secret_token}") in seen_auth
    assert ("cdn-lfs.example.net", None) in seen_auth

    # Token never persisted to downloads_state.json
    state_file = tmp_path / "plinth" / "downloads_state.json"
    assert state_file.exists()
    assert secret_token not in state_file.read_text(encoding="utf-8")


def test_hf_download_endpoint_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    client = TestClient(app)

    bad_cat = client.post(
        "/api/models/huggingface/download",
        json={"url": "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth", "category": "invalid"},
    )
    assert bad_cat.status_code == 400

    bad_url = client.post(
        "/api/models/huggingface/download",
        json={"url": "https://not-hf.example.com/a/b/resolve/main/x.pth", "category": "upscalers"},
    )
    assert bad_url.status_code == 400


# ---------------------------------------------------------------------------
# 3. Recommended Upscalers Catalog & Installed Detection
# ---------------------------------------------------------------------------


def test_recommended_upscalers_catalog_and_installed_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))

    assert len(RECOMMENDED_UPSCALERS) == 6
    ids = [e["id"] for e in RECOMMENDED_UPSCALERS]
    assert "4x-realwebphoto-v4-dat2" in ids
    assert "4x-nomos2-hq-dat2" in ids
    assert "4x-nomoswebphoto-realplksr" in ids
    assert "realesrgan-x4plus" not in ids
    assert "4x-nmkd-superscale-sp" not in ids
    for entry in RECOMMENDED_UPSCALERS:
        norm = normalize_huggingface_download(url=entry["download_url"])
        assert norm["download_url"] == entry["download_url"]
        assert entry["size_bytes"] > 10_000_000

    client = TestClient(app)
    r1 = client.get("/api/models/upscalers/recommended")
    assert r1.status_code == 200
    items1 = r1.json()["items"]
    assert len(items1) == len(RECOMMENDED_UPSCALERS)
    assert all(item["installed"] is False for item in items1)

    # Install one in models/upscalers and one in legacy models/ESRGAN
    up_dir = tmp_path / "models" / "upscalers"
    esrgan_dir = tmp_path / "models" / "ESRGAN"
    up_dir.mkdir(parents=True, exist_ok=True)
    esrgan_dir.mkdir(parents=True, exist_ok=True)
    (up_dir / "4x-UltraSharp.pth").write_bytes(b"PTH")
    (esrgan_dir / "4x_NMKD-Siax_200k.pth").write_bytes(b"PTH")

    items2 = get_recommended_upscalers()
    by_file = {i["filename"]: i for i in items2}
    assert by_file["4x-UltraSharp.pth"]["installed"] is True
    assert by_file["4x_NMKD-Siax_200k.pth"]["installed"] is True
    assert by_file["4xRealWebPhoto_v4_dat2.safetensors"]["installed"] is False
    assert by_file["4xNomos2_hq_dat2.safetensors"]["installed"] is False
