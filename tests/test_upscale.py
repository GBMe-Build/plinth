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
# ---------------------------------------------------------------------------
# 5. CIE LAB High-Pass Luminance-Only Fidelity Lock
# ---------------------------------------------------------------------------


def _compute_ssim_1d(xs: list[float], ys: list[float], data_range: float = 100.0) -> float:
    n = len(xs)
    assert n == len(ys) and n > 0
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs) / n
    vy = sum((y - my) ** 2 for y in ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / n
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    return ((2.0 * mx * my + c1) * (2.0 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))


def test_lab_highpass_locks_chroma_and_lowpass_luminance_while_transferring_microdetail() -> None:
    import math
    from app.services.native_worker import (
        _gaussian_blur_2d_py,
        _rgb_pixel_to_lab,
        apply_lab_highpass_detail,
    )

    w, h = 96, 96
    # Base image: smooth portrait-like color/luminance gradient (warm skin tone to cool background)
    base_bytes = bytearray(w * h * 3)
    det_bytes = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            r = int(100 + 80 * (x / (w - 1)))
            g = int(85 + 60 * (y / (h - 1)))
            b = int(70 + 75 * (1.0 - x / (w - 1)))
            idx = (y * w + x) * 3
            base_bytes[idx] = r
            base_bytes[idx + 1] = g
            base_bytes[idx + 2] = b

            # Synthetic detail image: HUGE color cast (+45 green, -35 red, +30 blue),
            # brightness shift (+25), PLUS fine high-frequency micro-texture (+/-14 checkerboard/ripple)
            hf_ripple = int(round(14.0 * math.sin(x * math.pi * 0.5) * math.cos(y * math.pi * 0.5)))
            det_bytes[idx] = max(0, min(255, r - 35 + 25 + hf_ripple))
            det_bytes[idx + 1] = max(0, min(255, g + 45 + 25 + hf_ripple))
            det_bytes[idx + 2] = max(0, min(255, b + 30 + 25 + hf_ripple))

    base_img = Image.frombytes("RGB", (w, h), bytes(base_bytes))
    detail_img = Image.frombytes("RGB", (w, h), bytes(det_bytes))

    # detail_strength=0.0 must be an exact pixel no-op
    noop = apply_lab_highpass_detail(base_img, detail_img, 0.0)
    assert noop.tobytes() == base_img.tobytes()

    # detail_strength=0.25 locks chroma and low-pass luminance while transferring HF micro-detail
    out_img = apply_lab_highpass_detail(base_img, detail_img, 0.25)
    assert out_img.size == base_img.size

    base_px = base_img.tobytes()
    out_px = out_img.tobytes()
    L_base, a_base, b_base = [], [], []
    L_out, a_out, b_out = [], [], []
    for i in range(w * h):
        b3 = i * 3
        lb, ab, bb = _rgb_pixel_to_lab(base_px[b3], base_px[b3 + 1], base_px[b3 + 2])
        lo, ao, bo = _rgb_pixel_to_lab(out_px[b3], out_px[b3 + 1], out_px[b3 + 2])
        L_base.append(lb)
        a_base.append(ab)
        b_base.append(bb)
        L_out.append(lo)
        a_out.append(ao)
        b_out.append(bo)

    # 1. Chroma (a, b) is locked to base_img (only uint8 RGB rounding tolerance)
    mean_da = sum(abs(x - y) for x, y in zip(a_base, a_out)) / len(a_base)
    mean_db = sum(abs(x - y) for x, y in zip(b_base, b_out)) / len(b_base)
    assert mean_da < 0.6, f"Chroma a drifted: mean_da={mean_da}"
    assert mean_db < 0.6, f"Chroma b drifted: mean_db={mean_db}"

    # 2. Low-pass luminance (sigma=4px) preserves structure & lighting: SSIM >= 0.995
    Lb_lp = _gaussian_blur_2d_py(L_base, w, h, 4.0)
    Lo_lp = _gaussian_blur_2d_py(L_out, w, h, 4.0)
    ssim_lp = _compute_ssim_1d(Lb_lp, Lo_lp, data_range=100.0)
    assert ssim_lp >= 0.995, f"Low-pass luminance SSIM too low: {ssim_lp}"

    # 3. High-frequency micro-detail WAS transferred (output differs from base at pixel level)
    mean_dL = sum(abs(x - y) for x, y in zip(L_base, L_out)) / len(L_base)
    assert mean_dL > 0.5, f"Expected high-frequency micro-detail transfer, got mean_dL={mean_dL}"


# ---------------------------------------------------------------------------
# 6. Strict spandrel Error Handling (No Silent Lanczos Fallback)
# ---------------------------------------------------------------------------


def test_missing_or_failing_spandrel_model_raises_instead_of_lanczos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types
    from app.services.native_worker import _upscale_image

    src = Image.new("RGB", (32, 32), (120, 140, 160))

    # Missing model must raise RuntimeError (never silently return Lanczos)
    with pytest.raises(RuntimeError, match="not found"):
        _upscale_image(src, "4xRealWebPhoto_v4_dat2", 64, 64, [tmp_path])

    # Present model file where spandrel fails to load must raise RuntimeError
    fake_model = tmp_path / "4xRealWebPhoto_v4_dat2.safetensors"
    fake_model.write_bytes(b"corrupt")

    fake_spandrel = types.ModuleType("spandrel")
    class _BrokenLoader:
        def load_from_file(self, path: str) -> Any:
            raise ValueError("simulated corrupt weights")
    fake_spandrel.ModelLoader = _BrokenLoader  # type: ignore[attr-defined]
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_np = types.ModuleType("numpy")
    monkeypatch.setitem(sys.modules, "spandrel", fake_spandrel)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "numpy", fake_np)

    with pytest.raises(RuntimeError, match="failed"):
        _upscale_image(src, "4xRealWebPhoto_v4_dat2", 64, 64, [tmp_path])

    # Explicit "Lanczos" still works cleanly
    out = _upscale_image(src, "Lanczos", 64, 64, [tmp_path])
    assert out.size == (64, 64)


# ---------------------------------------------------------------------------
# 7. EXIF Orientation Transpose on Upload
# ---------------------------------------------------------------------------


def test_upscale_job_applies_exif_orientation_transpose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.services.upscale_jobs import UpscaleJobManager

    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))

    # Create a 60x30 JPEG with EXIF Orientation=6 (90 deg CW -> should become 30x60)
    raw_im = Image.new("RGB", (60, 30), (180, 110, 90))
    exif = raw_im.getexif()
    exif[274] = 6  # Orientation tag = Rotate 90 CW
    buf = io.BytesIO()
    raw_im.save(buf, format="JPEG", exif=exif.tobytes())
    jpeg_bytes = buf.getvalue()

    def _fake_upscale(payload: dict[str, Any], *, progress_cb: Any = None) -> dict[str, Any]:
        with Image.open(payload["image_path"]) as src:
            assert src.size == (30, 60), f"Expected transposed 30x60, got {src.size}"
            out = src.resize((60, 120), Image.Resampling.LANCZOS)
        out.save(payload["output_path"], format="PNG")
        return {
            "output_path": payload["output_path"],
            "output_width": 60,
            "output_height": 120,
            "warning": "",
        }

    monkeypatch.setattr("app.services.upscale_jobs.native_engine.upscale", _fake_upscale)
    mgr = UpscaleJobManager()
    job = mgr.start_job(
        image_bytes=jpeg_bytes,
        original_filename="rotated.jpg",
        upscaler_model="Lanczos",
        scale=2.0,
    )
    assert job["source_width"] == 30
    assert job["source_height"] == 60
    assert job["output_width"] == 60
    assert job["output_height"] == 120

    deadline = time.time() + 5.0
    final_job = job
    while time.time() < deadline:
        cur = mgr.get_job(job["job_id"])
        assert cur is not None
        final_job = cur
        if cur["status"] != "running":
            break
        time.sleep(0.05)
    assert final_job["status"] == "done"


# ---------------------------------------------------------------------------
# 8. Auto Detail Checkpoint Guardrail & Pony Checkpoint Warning
# ---------------------------------------------------------------------------


def test_auto_detail_checkpoint_errors_when_no_checkpoint_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.services.native_engine import NativeEngineManager
    from app.services.native_worker import _detect_detail_checkpoint_warning

    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    ckpt_dir = tmp_path / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Even though a checkpoint exists on disk, "auto" must NOT silently grab it
    (ckpt_dir / "ponyDiffusionV6XL.safetensors").write_bytes(b"FAKE")

    mgr = NativeEngineManager()
    mgr._loaded_checkpoint = None
    monkeypatch.setattr("app.services.native_engine.gpu_coordinator.acquire_native", lambda **kw: None)

    with pytest.raises(ValueError, match="No checkpoint is currently loaded"):
        mgr.upscale(
            {
                "image_path": str(tmp_path / "in.png"),
                "output_path": str(tmp_path / "out.png"),
                "upscaler_model": "Lanczos",
                "scale": 2.0,
                "detail_strength": 0.15,
                "detail_checkpoint": "auto",
            }
        )

    # Verify Pony/anime warning detection
    assert "Pony/anime" in _detect_detail_checkpoint_warning("/workspace/models/checkpoints/ponyDiffusionV6XL.safetensors")
    assert "Pony/anime" in _detect_detail_checkpoint_warning("/workspace/models/checkpoints/illustriousXL_v10.safetensors")
    assert _detect_detail_checkpoint_warning("/workspace/models/checkpoints/RealTastic_Pro_V2.safetensors") == ""


def test_spandrel_upscaler_runtime_deps_are_declared_and_installed_on_runpod() -> None:
    """spandrel is installed with --no-deps into native_extras, so einops (imported while spandrel
    registers DAT/DAT2, HAT, CRAFT, ...) must be declared and ensured by the RunPod startup script."""
    root = Path(__file__).resolve().parents[1]
    req_lines = [
        line.split("#", 1)[0].strip().lower()
        for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
    ]
    assert any(line.startswith("einops") for line in req_lines), "einops missing from requirements.txt"

    start = (root / "runpod" / "start.sh").read_text(encoding="utf-8")
    assert "MISSING_SPANDREL_DEPS" in start
    for mod in ("einops", "torchvision", "typing_extensions"):
        assert f'("{mod}", "{mod}")' in start, f"{mod} not checked by runpod/start.sh"
    assert "--target /workspace/plinth/native_extras $MISSING_SPANDREL_DEPS" in start


def test_spandrel_architectures_import_when_available() -> None:
    """When spandrel + torch are installed (GPU runtime), the curated upscaler architectures import."""
    pytest.importorskip("torch")
    pytest.importorskip("spandrel")
    import importlib

    for mod in (
        "spandrel.architectures.DAT",
        "spandrel.architectures.HAT",
        "spandrel.architectures.PLKSR",
        "spandrel.architectures.ESRGAN",
    ):
        importlib.import_module(mod)
    import spandrel

    assert hasattr(spandrel, "ModelLoader")


def test_upscale_again_reuses_original_source_not_upscaled_result() -> None:
    """'Upscale Again' must reload the original source photo. Feeding the result back in
    multiplies pixels by scale^2 per click, making each successive upscale slower."""
    js = (Path(__file__).resolve().parents[1] / "app" / "static" / "upscale.js").read_text(encoding="utf-8")
    start = js.index("async function upscaleResultAgain()")
    body = js[start : js.index("\n  }\n", start)]
    assert "job.source_url" in body
    assert "job.result_url" not in body
    assert "sourcePath: url" in body


class _FakePipe:
    def __init__(self, device: str = "cuda:0") -> None:
        self.device = device
        self.moves: list[str] = []

    def to(self, device: str) -> "_FakePipe":
        self.moves.append(str(device))
        self.device = "cuda:0" if str(device).startswith("cuda") else str(device)
        return self


def test_upscale_offloads_resident_pipeline_and_restores_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A checkpoint left loaded by Generate is moved off the GPU while spandrel runs and put back after."""
    import sys
    import types

    from app.services.native_worker import NativeWorker

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        synchronize=lambda: None,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    worker = NativeWorker(cancel_flag_path="")
    pipe = _FakePipe("cuda:0")
    worker.pipe = pipe
    worker.img2img_pipe = pipe

    seen: dict[str, list[str]] = {}
    def spy_upscale(*args, **kwargs):
        seen["during"] = list(pipe.moves)
        img = args[0]
        return img.resize((args[2], args[3]), Image.Resampling.LANCZOS)

    monkeypatch.setattr("app.services.native_worker._upscale_image", spy_upscale)
    src = Image.open(io.BytesIO(_make_gradient_png(32, 40))).convert("RGB")
    buf = io.BytesIO()
    src.save(buf, format="PNG")
    import base64

    res = worker.handle_upscale(
        {
            "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "upscaler_model": "Lanczos",
            "scale": 2.0,
            "detail_strength": 0.0,
        }
    )
    assert res["output_width"] == 64 and res["output_height"] == 80
    assert seen["during"] == ["cpu"], "pipeline should be on CPU while the upscaler runs"
    assert pipe.moves == ["cpu", "cuda"], "pipeline should be restored to CUDA after the upscale"
    assert str(pipe.device).startswith("cuda")


def test_repeated_upscale_runs_keep_constant_size_and_flat_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Five consecutive upscale jobs through the real job manager + worker handle_upscale:
    output dimensions stay constant (no compounding) and memory does not grow run over run."""
    import gc
    import tracemalloc

    from app.services import native_engine as ne_mod
    from app.services.native_worker import NativeWorker

    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    worker = NativeWorker(cancel_flag_path=str(tmp_path / "cancel.flag"))

    def inproc_send(cmd, payload=None, *, progress_cb=None):
        assert cmd == "upscale"
        return {"ok": True, "result": worker.handle_upscale(dict(payload or {}))}

    monkeypatch.setattr(ne_mod.native_engine, "_send_command", inproc_send)

    src_bytes = _make_gradient_png(96, 128)
    durations: list[float] = []
    peaks: list[int] = []
    dims: list[tuple[int, int]] = []
    for _ in range(5):
        gc.collect()
        tracemalloc.start()
        t0 = time.perf_counter()
        job = upscale_job_manager.start_job(
            image_bytes=src_bytes,
            original_filename="repeat.png",
            upscaler_model="Lanczos",
            scale=2.0,
        )
        done = _wait_job(job["job_id"])
        durations.append(time.perf_counter() - t0)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks.append(peak)
        assert done["status"] == "done", done
        dims.append((done["output_width"], done["output_height"]))
        assert done["source_url"].endswith("/source")

    assert dims == [(192, 256)] * 5, dims
    # Later runs must not balloon: allow generous slack for scheduler noise, reject growth trends.
    assert max(durations[1:]) < max(0.5, durations[0] * 4 + 0.5), durations
    assert peaks[-1] < peaks[0] * 1.5 + 2_000_000, peaks


# ---------------------------------------------------------------------------
# Regression: same image re-run (same or changed settings) never compounds size;
# tile batching stays active across consecutive runs.
# ---------------------------------------------------------------------------


def _lanczos_worker_send(worker):
    def inproc_send(cmd, payload=None, *, progress_cb=None):
        assert cmd == "upscale"
        return {"ok": True, "result": worker.handle_upscale(dict(payload or {}))}

    return inproc_send


def _run_job_sync(image_bytes: bytes, name: str, **kw) -> dict:
    job = upscale_job_manager.start_job(
        image_bytes=image_bytes,
        original_filename=name,
        upscaler_model=kw.pop("upscaler_model", "Lanczos"),
        scale=kw.pop("scale", 2.0),
        **kw,
    )
    done = _wait_job(job["job_id"])
    assert done["status"] == "done", done
    return done


def test_same_image_rerun_with_changed_settings_never_uses_previous_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """same image -> upscale -> change settings -> upscale again -> upscale a 3rd time.
    Input/output dims must stay identical to run 1 (never compound), and each job's stored
    source.png must be the original photo."""
    from app.services import native_engine as ne_mod
    from app.services.native_worker import NativeWorker

    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    worker = NativeWorker(cancel_flag_path=str(tmp_path / "cancel.flag"))
    monkeypatch.setattr(ne_mod.native_engine, "_send_command", _lanczos_worker_send(worker))

    src = _make_gradient_png(208, 288)  # 832x1152 aspect, small for speed
    runs = [
        _run_job_sync(src, "same.png", tile_size=512),
        _run_job_sync(src, "same.png", tile_size=768, tile_overlap=32),  # changed settings
        _run_job_sync(src, "same.png", output_format="webp"),  # changed settings again
    ]
    for r in runs:
        assert (r["source_width"], r["source_height"]) == (208, 288), r
        assert (r["output_width"], r["output_height"]) == (416, 576), r
        stored = Image.open(upscale_job_manager.get_file_path(r["job_id"], "source"))
        assert stored.size == (208, 288)
        diag = r.get("diagnostics") or {}
        assert diag.get("input_width") == 208 and diag.get("target_width") == 416, diag

    # Re-submitting a previous job's SOURCE url (Upscale Again path) stays at original size.
    again = _run_job_sync(
        upscale_job_manager.resolve_existing_source(runs[-1]["source_url"])[0], "same.png"
    )
    assert (again["source_width"], again["output_width"]) == (208, 416)


def test_four_consecutive_upscales_same_and_new_images_keep_independent_dims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.services import native_engine as ne_mod
    from app.services.native_worker import NativeWorker

    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    worker = NativeWorker(cancel_flag_path=str(tmp_path / "cancel.flag"))
    monkeypatch.setattr(ne_mod.native_engine, "_send_command", _lanczos_worker_send(worker))

    a = _make_gradient_png(208, 288)
    b = _make_gradient_png(160, 240)
    dims = []
    times = []
    for data, name in ((a, "a.png"), (a, "a.png"), (b, "b.png"), (a, "a.png")):
        t0 = time.perf_counter()
        r = _run_job_sync(data, name)
        times.append(time.perf_counter() - t0)
        dims.append((r["source_width"], r["source_height"], r["output_width"], r["output_height"]))
    assert dims == [(208, 288, 416, 576), (208, 288, 416, 576), (160, 240, 320, 480), (208, 288, 416, 576)], dims
    assert max(times[1:]) < max(1.0, times[0] * 4 + 0.5), times


def test_frontend_reruns_always_submit_immutable_original_source() -> None:
    js = (Path(__file__).resolve().parents[1] / "app" / "static" / "upscale.js").read_text(encoding="utf-8")
    start = js.index("async function startUpscaleRun()")
    body = js[start : js.index("\n  }\n", start)]
    assert "upState.originalSourceFile || upState.sourceFile" in body
    assert "result_url" not in body
    # Completion handler never writes the result back into the source state.
    done = js.index('if (job.status === "done")')
    done_body = js[done : done + 400]
    for bad in ("sourceFile =", "sourceUrl =", "sourcePath =", "originalSourceFile ="):
        assert bad not in done_body, bad
    # sendToUpscale redirects any previous upscale RESULT url to that job's original source.
    send = js.index("async function sendToUpscale(payload)")
    send_body = js[send : js.index("\n  }\n", send)]
    assert "(result|download)" in send_body and '+ "/source"' in send_body
    again = js.index("async function upscaleResultAgain()")
    again_body = js[again : js.index("\n  }\n", again)]
    assert "job.source_url" in again_body and "job.result_url" not in again_body


def test_usable_free_vram_counts_reusable_pytorch_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run 2+ may leave reserved-but-unallocated blocks; driver free alone under-reports."""
    import sys
    import types

    from app.services.native_worker import _cuda_vram_info, recommended_spandrel_tile_batch

    gb = 1024 ** 3
    fake = types.ModuleType("torch")
    fake.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        mem_get_info=lambda: (4 * gb, 48 * gb),  # driver says only 4 GiB free
        memory_reserved=lambda: 30 * gb,
        memory_allocated=lambda: 8 * gb,  # 22 GiB reserved-but-reusable
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    free, total = _cuda_vram_info()
    assert total == 48 * gb
    assert free == 26 * gb
    assert recommended_spandrel_tile_batch(free, total, tile_size=512) >= 4
    # Without counting the cache the same reading would have dropped batching to 1.
    assert recommended_spandrel_tile_batch(4 * gb, 48 * gb, tile_size=512) == 1


def test_tile_batching_active_on_photo_aspect_ratios_832x1152_and_1664x2304() -> None:
    for w, h in ((832, 1152), (1664, 2304)):
        tiles = compute_tile_grid(w, h, tile_size=512, tile_overlap=64)
        sizes = {(x1 - x0, y1 - y0) for x0, y0, x1, y1 in tiles}
        assert sizes == {(512, 512)}, (w, h, sizes)
        assert len(tiles) > 4

    src = Image.open(io.BytesIO(_make_gradient_png(832, 1152))).convert("RGB")
    stats: dict = {}
    calls: list[int] = []

    def single(tile: Image.Image) -> Image.Image:
        return tile.resize((tile.width * 2, tile.height * 2), Image.Resampling.NEAREST)

    def batched(tiles: list) -> list:
        calls.append(len(tiles))
        return [single(t) for t in tiles]

    for _ in range(4):
        stats = {}
        calls.clear()
        out, scale = run_tiled_upscale(
            src, single, tile_size=512, tile_overlap=64, tile_batch_fn=batched, batch_size=6, stats=stats
        )
        assert out.size == (1664, 2304)
        assert stats["tile_batch"] == 6
        assert stats["batched_calls"] >= 1 and max(calls) > 1, (stats, calls)
