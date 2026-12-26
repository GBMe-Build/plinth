"""Targeted tests for Topaz-style photo upscaling & Models -> Upscalers."""

from __future__ import annotations

import io
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.model_manager import (
    CATEGORY_LABELS,
    VALID_CATEGORIES,
    chunked_upload_manager,
    model_manager,
    resolve_safe_model_path,
    sanitize_model_filename,
)
from app.services.native_worker import (
    GenerationCancelled,
    _upscale_image,
    compute_tile_grid,
    make_feather_mask,
    run_tiled_upscale,
)
from app.services.upscale_jobs import upscale_job_manager


def _make_gradient_png(w: int = 128, h: int = 96) -> bytes:
    raw = bytearray(w * h * 3)
    idx = 0
    for y in range(h):
        g = int(round(255.0 * y / max(1, h - 1)))
        for x in range(w):
            r = int(round(255.0 * x / max(1, w - 1)))
            b = max(0, min(255, int(round(255.0 - 0.5 * (r + g)))))
            raw[idx] = r
            raw[idx + 1] = g
            raw[idx + 2] = b
            idx += 3
    buf = io.BytesIO()
    Image.frombytes("RGB", (w, h), bytes(raw)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Models -> Upscalers Category & .pth Preservation
# ---------------------------------------------------------------------------


def test_upscalers_category_and_pth_preservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))

    assert "upscalers" in VALID_CATEGORIES
    assert CATEGORY_LABELS["upscalers"] == "Upscalers"

    # .pth and .pt preserved for upscalers (never renamed to .safetensors)
    assert sanitize_model_filename("4x-UltraSharp.pth", category="upscalers") == "4x-UltraSharp.pth"
    assert sanitize_model_filename("RealESRGAN_x4plus.pt", category="upscalers") == "RealESRGAN_x4plus.pt"
    assert sanitize_model_filename("4x-NMKD.safetensors", category="upscalers") == "4x-NMKD.safetensors"

    # Put one file in models/upscalers and one in legacy models/ESRGAN
    up_dir = tmp_path / "models" / "upscalers"
    esrgan_dir = tmp_path / "models" / "ESRGAN"
    up_dir.mkdir(parents=True, exist_ok=True)
    esrgan_dir.mkdir(parents=True, exist_ok=True)

    (up_dir / "4x-UltraSharp.pth").write_bytes(b"FAKE_PTH_WEIGHTS_PRIMARY")
    (esrgan_dir / "RealESRGAN_x4plus.pth").write_bytes(b"FAKE_PTH_WEIGHTS_ESRGAN")
    # Duplicate name in ESRGAN should be deduplicated in favor of primary
    (esrgan_dir / "4x-UltraSharp.pth").write_bytes(b"DUPLICATE_IGNORED")

    lib = model_manager.list_library(category="upscalers")
    names = [item["filename"] for item in lib["items"]]
    assert names == ["4x-UltraSharp.pth", "RealESRGAN_x4plus.pth"]
    assert lib["counts"]["upscalers"] == 2

    # Alias lookup finds ESRGAN file and blocks path traversal
    found = resolve_safe_model_path("upscalers", "RealESRGAN_x4plus.pth", search_aliases=True)
    assert found == (esrgan_dir / "RealESRGAN_x4plus.pth").resolve()

    with pytest.raises(ValueError):
        resolve_safe_model_path("upscalers", "../checkpoints/evil.pth", search_aliases=True)

    # Streaming download works for file located in models/ESRGAN
    client = TestClient(app)
    dl = client.get("/api/models/library/upscalers/RealESRGAN_x4plus.pth/download")
    assert dl.status_code == 200
    assert dl.content == b"FAKE_PTH_WEIGHTS_ESRGAN"


def test_chunked_upload_pth_upscaler_skips_safetensors_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    payload = b"PK\x03\x04NOT_SAFETENSORS_TORCH_PTH_DATA" * 16

    session = chunked_upload_manager.init_upload(
        category="upscalers",
        filename="4x-CustomPhoto.pth",
        size_bytes=len(payload),
    )
    assert session["filename"] == "4x-CustomPhoto.pth"

    chunked_upload_manager.write_chunk(session["upload_id"], 0, [payload])
    done = chunked_upload_manager.complete(session["upload_id"])
    assert done["ok"] is True
    assert done["filename"] == "4x-CustomPhoto.pth"
    assert (tmp_path / "models" / "upscalers" / "4x-CustomPhoto.pth").read_bytes() == payload

    # Invalid .safetensors upload to upscalers is still rejected
    bad_st = b"<html>login wall</html>"
    s2 = chunked_upload_manager.init_upload(
        category="upscalers",
        filename="bad_model.safetensors",
        size_bytes=len(bad_st),
    )
    chunked_upload_manager.write_chunk(s2["upload_id"], 0, [bad_st])
    with pytest.raises(ValueError, match="Uploaded file rejected"):
        chunked_upload_manager.complete(s2["upload_id"])


# ---------------------------------------------------------------------------
# 2. Tiled Upscaling + Feathered Seam Blending Math
# ---------------------------------------------------------------------------


def test_tile_grid_and_feather_blending_seamless() -> None:
    tiles = compute_tile_grid(200, 150, tile_size=96, tile_overlap=24)
    assert len(tiles) >= 4
    # Full coverage check
    assert min(t[0] for t in tiles) == 0
    assert min(t[1] for t in tiles) == 0
    assert max(t[2] for t in tiles) == 200
    assert max(t[3] for t in tiles) == 150

    mask = make_feather_mask(64, 64, fade_left=16, fade_top=16, fade_right=16, fade_bottom=16)
    assert len(mask) == 64 and len(mask[0]) == 64
    min_val = min(float(v) for row in mask for v in row)
    assert min_val > 0.0
    assert pytest.approx(float(mask[32][32]), abs=1e-5) == 1.0

    # Seamless 2x tiled upscale of a smooth gradient
    src = Image.open(io.BytesIO(_make_gradient_png(160, 120))).convert("RGB")
    progress_calls: list[tuple[int, int]] = []

    def fake_2x_tile(tile: Image.Image) -> Image.Image:
        return tile.resize((tile.width * 2, tile.height * 2), Image.Resampling.BILINEAR)

    blended, native_scale = run_tiled_upscale(
        src,
        fake_2x_tile,
        tile_size=80,
        tile_overlap=20,
        progress_cb=lambda c, t: progress_calls.append((c, t)),
    )
    assert blended.size == (320, 240)
    assert pytest.approx(native_scale, abs=0.01) == 2.0
    assert progress_calls[-1][0] == progress_calls[-1][1]

    ref = src.resize((320, 240), Image.Resampling.BILINEAR)
    b_bytes = blended.tobytes()
    r_bytes = ref.tobytes()
    mean_diff = sum(abs(a - b) for a, b in zip(b_bytes, r_bytes)) / float(len(b_bytes))
    # Smooth gradient should have near-zero seam error across tile boundaries
    assert mean_diff < 1.5

    # Cancellation support
    with pytest.raises(GenerationCancelled):
        run_tiled_upscale(src, fake_2x_tile, tile_size=80, tile_overlap=20, cancel_check=lambda: True)


def test_upscale_image_exact_non_integer_target_dims() -> None:
    src = Image.open(io.BytesIO(_make_gradient_png(100, 80))).convert("RGB")
    out = _upscale_image(src, "Lanczos", 250, 200, [])
    assert out.size == (250, 200)


# ---------------------------------------------------------------------------
# 3. Standalone Upscale API Endpoints
# ---------------------------------------------------------------------------


def test_upscale_api_lifecycle_and_save_gallery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))

    # Stub native_engine.upscale to run pure-CPU Lanczos quickly without spawning a GPU worker
    def fake_engine_upscale(payload, *, progress_cb=None):
        if progress_cb:
            progress_cb({"phase": "upscaling", "current_step": 1, "total_steps": 2, "percent": 45.0, "message": "Upscaling tiles (1/2)…"})
        src = Image.open(payload["image_path"]).convert("RGB")
        tw = int(round(src.width * float(payload["scale"])))
        th = int(round(src.height * float(payload["scale"])))
        out = src.resize((tw, th), Image.Resampling.LANCZOS)
        fmt = payload.get("output_format", "png")
        out_path = Path(payload["output_path"])
        if fmt == "jpg":
            out.save(out_path, format="JPEG", quality=int(payload.get("jpg_quality", 95)))
        else:
            out.save(out_path, format="PNG")
        if progress_cb:
            progress_cb({"phase": "saving", "current_step": 1, "total_steps": 1, "percent": 96.0, "message": "Saving…"})
        return {
            "output_path": str(out_path),
            "source_width": src.width,
            "source_height": src.height,
            "output_width": tw,
            "output_height": th,
            "output_format": fmt,
            "parameters_text": "Upscaled with 4x-UltraSharp, Scale: 2.00x",
        }

    monkeypatch.setattr("app.services.upscale_jobs.native_engine.upscale", fake_engine_upscale)
    monkeypatch.setattr("app.services.upscale_jobs.native_engine.interrupt", lambda: {"ok": True})

    client = TestClient(app)
    png_bytes = _make_gradient_png(64, 48)

    resp = client.post(
        "/api/upscale/jobs",
        files={"file": ("portrait.png", png_bytes, "image/png")},
        data={
            "upscaler_model": "4x-UltraSharp",
            "scale": "2.0",
            "detail_strength": "0.0",
            "output_format": "png",
        },
    )
    assert resp.status_code == 200
    job = resp.json()["job"]
    job_id = job["job_id"]

    # Poll until finished
    deadline = time.time() + 5.0
    while time.time() < deadline:
        st = client.get(f"/api/upscale/jobs/{job_id}").json()["job"]
        if st["status"] in ("done", "error", "canceled"):
            job = st
            break
        time.sleep(0.05)

    assert job["status"] == "done"
    assert job["output_width"] == 128
    assert job["output_height"] == 96

    # Download endpoint sets attachment & media type
    dl = client.get(f"/api/upscale/jobs/{job_id}/download")
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "image/png"
    assert "attachment" in dl.headers.get("content-disposition", "").lower()

    # Save to Gallery
    sg = client.post(f"/api/upscale/jobs/{job_id}/save-gallery")
    assert sg.status_code == 200
    sg_data = sg.json()
    assert sg_data["ok"] is True
    assert sg_data["job"]["saved_to_gallery"] is True

    # Cancel endpoint on existing job returns 200
    cn = client.post(f"/api/upscale/jobs/{job_id}/cancel")
    assert cn.status_code == 200

    # Path traversal in source_path rejected with 400
    bad = client.post(
        "/api/upscale/jobs",
        data={"source_path": "/etc/passwd", "upscaler_model": "4x-UltraSharp", "scale": "2.0"},
    )
    assert bad.status_code == 400


# ---------------------------------------------------------------------------
# Regression: upscale must use the REAL GPU coordinator (RunPod AttributeError)
# ---------------------------------------------------------------------------


def _wait_job(job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    job = upscale_job_manager.get_job(job_id)
    while time.time() < deadline:
        job = upscale_job_manager.get_job(job_id)
        if job["status"] in ("done", "error", "canceled"):
            break
        time.sleep(0.05)
    return job


def test_upscale_job_runner_uses_real_gpu_coordinator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the upscale job through the real NativeEngineManager.upscale and the real
    gpu_coordinator singleton. Only the worker subprocess I/O is stubbed, so a missing
    coordinator method (e.g. 'GpuCoordinator' object has no attribute 'acquire') fails here."""
    from app.services import native_engine as ne_mod
    from app.services.gpu_coordinator import GpuBusyError, gpu_coordinator

    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    gpu_coordinator.reset()

    sent: list[tuple[str, dict]] = []

    def fake_send_command(cmd, payload=None, *, progress_cb=None):
        sent.append((cmd, dict(payload or {})))
        assert cmd == "upscale"
        src = Image.open(payload["image_path"]).convert("RGB")
        tw = int(round(src.width * float(payload["scale"])))
        th = int(round(src.height * float(payload["scale"])))
        src.resize((tw, th), Image.Resampling.LANCZOS).save(payload["output_path"], format="PNG")
        if progress_cb:
            progress_cb({"type": "progress", "phase": "upscaling", "current_step": 1, "total_steps": 1, "percent": 90.0})
        return {"ok": True, "result": {"output_width": tw, "output_height": th, "output_format": "png"}}

    # Stub only the subprocess transport; native_engine.upscale itself runs for real.
    monkeypatch.setattr(ne_mod.native_engine, "_send_command", fake_send_command)
    assert ne_mod.gpu_coordinator is gpu_coordinator

    try:
        job = upscale_job_manager.start_job(
            image_bytes=_make_gradient_png(64, 48),
            original_filename="portrait.png",
            upscaler_model="Lanczos",
            scale=2.0,
            detail_strength=0.0,
        )
        done = _wait_job(job["job_id"])
        assert done["status"] == "done", done.get("error") or done.get("message")
        assert done["output_width"] == 128 and done["output_height"] == 96
        assert sent and sent[0][0] == "upscale"
        status = gpu_coordinator.get_status()
        assert status["owner"] == "native"
        assert status["detail"] == "Lanczos"

        # While training owns the GPU, upscale must be refused with the normal busy
        # message (same handoff rule as Generate), not crash with an AttributeError.
        gpu_coordinator.register_live_checker("training", lambda: True)
        gpu_coordinator.acquire_for_heavy_task("training", detail="busy-proj")
        sent.clear()
        job2 = upscale_job_manager.start_job(
            image_bytes=_make_gradient_png(32, 32),
            original_filename="second.png",
            upscaler_model="Lanczos",
            scale=2.0,
            detail_strength=0.0,
        )
        failed = _wait_job(job2["job_id"])
        assert failed["status"] == "error"
        assert "training" in (failed.get("error") or "").lower()
        assert "attribute" not in (failed.get("error") or "").lower()
        assert sent == []
        with pytest.raises(GpuBusyError):
            gpu_coordinator.acquire_native()
    finally:
        gpu_coordinator.register_live_checker("training", lambda: False)
        gpu_coordinator.reset()
