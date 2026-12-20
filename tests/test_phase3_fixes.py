"""Regression tests for all 5 Phase 3 live-test fixes:
1. Forge Neo routes auto-unload Plinth Native VRAM to 0 MB before running.
2. Hires Fix exact step parity (hr_second_pass_steps == 0 vs > 0) & VRAM-gated VAE tiling (<12 GB only).
3. Latent-space Hires Fix detection, SDXL fp32 VAE upcast gating, and Forge-parity scheduler config.
4. Seed reset (-1 / None always generates fresh random seeds via secrets, immune to random.seed) + valid HTML.
5. Stop/Cancel -> immediate second generation end-to-end (both manager and FastAPI HTTP routes).
"""

from __future__ import annotations

import base64
import io
import json
import random
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main as app_main
from app.main import app
from app.services import native_worker
from app.services.gpu_coordinator import gpu_coordinator
from app.services.native_engine import NativeEngineManager, native_engine


def _make_png_b64(color=(100, 140, 180), size=(64, 64)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _write_cancel_recovery_mock_worker(path: Path) -> Path:
    code = textwrap.dedent(
        """
        import argparse, base64, io, json, os, sys, time
        from PIL import Image

        parser = argparse.ArgumentParser()
        parser.add_argument("--cancel-flag", required=True)
        args = parser.parse_args()

        def emit(obj):
            sys.stdout.write(json.dumps(obj) + chr(10))
            sys.stdout.flush()

        def make_b64(color=(160, 120, 90)):
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), color).save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")

        emit({"type": "ready", "vram": {"cuda": True, "allocated_mb": 128, "reserved_mb": 256, "total_mb": 49152}})

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            rid = msg.get("id")
            cmd = msg.get("cmd")
            if cmd == "txt2img":
                steps = int(msg.get("steps", 6))
                cancelled = False
                for s in range(1, steps + 1):
                    if os.path.exists(args.cancel_flag):
                        cancelled = True
                        break
                    emit({"type": "progress", "phase": "base", "current_step": s, "total_steps": steps, "percent": round(s / steps * 100, 1)})
                    if msg.get("prompt") == "SLOW_CANCEL":
                        time.sleep(0.06)
                if cancelled:
                    try:
                        if os.path.exists(args.cancel_flag):
                            os.remove(args.cancel_flag)
                    except OSError:
                        pass
                    emit({"type": "response", "id": rid, "ok": False, "cancelled": True, "error": "Generation cancelled by user."})
                else:
                    seed = int(msg.get("seed", -1))
                    if seed < 0:
                        seed = int(time.time() * 1000) % 2000000000 + 1
                    emit({"type": "response", "id": rid, "ok": True, "result": {"images": [make_b64()], "all_seeds": [seed], "seed": seed, "infotexts": ["mock"], "notes": [], "arch": "sdxl"}})
            elif cmd == "shutdown":
                emit({"type": "response", "id": rid, "ok": True, "shutdown": True})
                break
        """
    )
    path.write_text(code.lstrip(), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Forge Neo routes auto-unload Plinth Native VRAM
# ---------------------------------------------------------------------------

def test_forge_routes_auto_unload_native_vram(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    unload_calls = []

    monkeypatch.setattr(native_engine, "get_status", lambda: {"running": True, "state": "idle"})
    monkeypatch.setattr(native_engine, "unload_and_stop", lambda: unload_calls.append("unloaded") or {"ok": True})

    async def fake_forge_request(method, endpoint, json_body=None, timeout=30.0):
        if endpoint == "/sdapi/v1/txt2img":
            return {"images": [_make_png_b64()], "info": json.dumps({"seed": 123, "all_seeds": [123]})}
        if endpoint == "/sdapi/v1/img2img":
            return {"images": [_make_png_b64(size=(96, 96))], "info": json.dumps({"seed": 123, "all_seeds": [123]})}
        if endpoint == "/sdapi/v1/options":
            return {"ok": True}
        return {}

    monkeypatch.setattr(app_main, "forge_request", fake_forge_request)
    client = TestClient(app)

    # 1. /api/forge/txt2img unloads native
    r1 = client.post("/api/forge/txt2img", json={"prompt": "portrait", "width": 64, "height": 64, "steps": 4})
    assert r1.status_code == 200
    assert len(unload_calls) == 1

    # 2. /api/forge/hires-fix unloads native
    r2 = client.post(
        "/api/forge/hires-fix",
        json={
            "image": "data:image/png;base64," + _make_png_b64(),
            "width": 64,
            "height": 64,
            "hr_scale": 1.5,
            "hr_upscaler": "None",
            "denoising_strength": 0.35,
            "seed": 123,
        },
    )
    assert r2.status_code == 200
    assert len(unload_calls) == 2

    # 3. /api/forge/options with sd_model_checkpoint unloads native
    r3 = client.post("/api/forge/options", json={"sd_model_checkpoint": "RealTastic_Pro_V2.safetensors"})
    assert r3.status_code == 200
    assert len(unload_calls) == 3

    # 4. /api/forge/options WITHOUT sd_model_checkpoint does NOT unload native
    r4 = client.post("/api/forge/options", json={"extra": {"sd_vae": "Automatic"}})
    assert r4.status_code == 200
    assert len(unload_calls) == 3


# ---------------------------------------------------------------------------
# 2. Hires Fix step calculation & VRAM-gated VAE tiling / fp32 upcast
# ---------------------------------------------------------------------------

def test_hires_step_calculation_matches_forge_semantics():
    # hr_second_pass_steps == 0 -> same as base steps; diffusers runs int(base * strength)
    diff_steps, actual = native_worker.compute_hires_steps(28, 0, 0.35)
    assert diff_steps == 28
    assert actual == int(28 * 0.35) == 9

    # hr_second_pass_steps > 0 -> diffusers MUST execute exact requested second-pass steps
    diff_steps2, actual2 = native_worker.compute_hires_steps(28, 12, 0.45)
    assert int(diff_steps2 * 0.45) == 12
    assert actual2 == 12

    diff_steps3, actual3 = native_worker.compute_hires_steps(28, 10, 0.35)
    assert int(diff_steps3 * 0.35) == 10
    assert actual3 == 10

    # Strength = 1.0 edge case
    diff_steps4, actual4 = native_worker.compute_hires_steps(20, 15, 1.0)
    assert diff_steps4 == 15
    assert actual4 == 15


def test_vram_gated_vae_tiling_and_fp32_upcast():
    gb = 1024 ** 3
    # Tiling ONLY when 0 < VRAM < 12 GB
    assert native_worker.should_enable_vae_tiling(8 * gb) is True
    assert native_worker.should_enable_vae_tiling(10 * gb) is True
    assert native_worker.should_enable_vae_tiling(12 * gb) is False
    assert native_worker.should_enable_vae_tiling(24 * gb) is False
    assert native_worker.should_enable_vae_tiling(48 * gb) is False
    assert native_worker.should_enable_vae_tiling(0) is False

    # SDXL fp32 VAE upcast enabled on >=16 GB GPUs (L40S 48 GB, 4090 24 GB, etc.)
    assert native_worker.should_upcast_vae(48 * gb, "sdxl") is True
    assert native_worker.should_upcast_vae(16 * gb, "sdxl") is True
    assert native_worker.should_upcast_vae(8 * gb, "sdxl") is False
    assert native_worker.should_upcast_vae(48 * gb, "sd15") is False


# ---------------------------------------------------------------------------
# 3. Latent-space Hires Fix detection & scheduler parity
# ---------------------------------------------------------------------------

def test_latent_upscaler_detection():
    assert native_worker.is_latent_upscaler("Latent") is True
    assert native_worker.is_latent_upscaler("Latent (bicubic)") is True
    assert native_worker.is_latent_upscaler("latent (nearest)") is True
    assert native_worker.is_latent_upscaler("4x-UltraSharp") is False
    assert native_worker.is_latent_upscaler("Lanczos") is False
    assert native_worker.is_latent_upscaler("None") is False


def test_build_scheduler_forge_parity(monkeypatch):
    captured = []

    class DummySched:
        def __init__(self, name):
            self.name = name

        @classmethod
        def from_config(cls, cfg, **kwargs):
            captured.append((cls.__name__, dict(kwargs)))
            return SimpleNamespace(cls=cls.__name__, kwargs=kwargs)

    class EulerAncestralDiscreteScheduler(DummySched): pass
    class EulerDiscreteScheduler(DummySched): pass
    class DPMSolverMultistepScheduler(DummySched): pass
    class DPMSolverSinglestepScheduler(DummySched): pass
    class DDIMScheduler(DummySched): pass
    class UniPCMultistepScheduler(DummySched): pass

    fake_diffusers = SimpleNamespace(
        EulerAncestralDiscreteScheduler=EulerAncestralDiscreteScheduler,
        EulerDiscreteScheduler=EulerDiscreteScheduler,
        DPMSolverMultistepScheduler=DPMSolverMultistepScheduler,
        DPMSolverSinglestepScheduler=DPMSolverSinglestepScheduler,
        DDIMScheduler=DDIMScheduler,
        UniPCMultistepScheduler=UniPCMultistepScheduler,
    )
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    fake_pipe = SimpleNamespace(scheduler=SimpleNamespace(config={"num_train_timesteps": 1000}))

    res_euler_a = native_worker._build_scheduler(fake_pipe, "Euler a", "Karras")
    assert res_euler_a.cls == "EulerAncestralDiscreteScheduler"
    assert res_euler_a.kwargs["use_karras_sigmas"] is True
    assert res_euler_a.kwargs["timestep_spacing"] == "leading"

    res_dpm = native_worker._build_scheduler(fake_pipe, "DPM++ 2M SDE", "Karras")
    assert res_dpm.cls == "DPMSolverMultistepScheduler"
    assert res_dpm.kwargs["algorithm_type"] == "sde-dpmsolver++"
    assert res_dpm.kwargs["solver_order"] == 2
    assert res_dpm.kwargs["use_karras_sigmas"] is True


# ---------------------------------------------------------------------------
# 4. Seed reset (-1 / None always fresh) & valid seed field HTML
# ---------------------------------------------------------------------------

def test_resolve_seed_random_never_stuck():
    # Even if Python's global random module is pinned to a constant seed, resolve_seed(-1) must vary
    seeds = set()
    for _ in range(12):
        random.seed(12345)
        s = native_worker.resolve_seed(-1)
        assert 1 <= s < 2**31
        seeds.add(s)
    assert len(seeds) >= 10, "resolve_seed(-1) should generate fresh random seeds every call"

    assert native_worker.resolve_seed(None) >= 1
    assert native_worker.resolve_seed("") >= 1
    assert native_worker.resolve_seed(0) == 0
    assert native_worker.resolve_seed(424242) == 424242


def test_seed_buttons_not_inside_label():
    html = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'class="field compact seed-field prompt-seed-row"' in html
    assert '<label for="genSeed">Seed' in html


# ---------------------------------------------------------------------------
# 5. Cancel -> immediate second generation end-to-end (manager + HTTP)
# ---------------------------------------------------------------------------

def test_cancel_then_immediate_second_generation_e2e(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    ckpt_dir = tmp_path / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "RealTastic_Pro_V2.safetensors").write_bytes(b"fake")

    mock_script = _write_cancel_recovery_mock_worker(tmp_path / "mock_cancel_worker.py")
    mgr = NativeEngineManager(worker_cmd=[sys.executable, "-u", str(mock_script)])

    # Wire routes_native to our isolated test manager
    from app import routes_native as rn

    monkeypatch.setattr(rn, "native_engine", mgr)
    client = TestClient(app)

    try:
        gpu_coordinator.reset()
        first_resp = {}

        def _run_first():
            r = client.post(
                "/api/native/txt2img",
                json={
                    "checkpoint": "RealTastic_Pro_V2.safetensors",
                    "prompt": "SLOW_CANCEL",
                    "steps": 30,
                    "seed": 111,
                },
            )
            first_resp["status"] = r.status_code
            first_resp["body"] = r.json()

        t = threading.Thread(target=_run_first)
        t.start()
        time.sleep(0.18)

        # Hit Stop endpoint
        r_stop = client.post("/api/native/interrupt")
        assert r_stop.status_code == 200
        assert r_stop.json()["cancelled"] is True

        t.join(timeout=5.0)
        assert not t.is_alive(), "Cancelled request hung instead of returning cleanly"
        assert first_resp["status"] == 200
        assert first_resp["body"]["cancelled"] is True
        assert first_resp["body"]["images"] == []
        assert mgr.get_status()["state"] == "idle"

        # Immediately start a second generation without restarting the server!
        r_second = client.post(
            "/api/native/txt2img",
            json={
                "checkpoint": "RealTastic_Pro_V2.safetensors",
                "prompt": "portrait second run",
                "steps": 4,
                "seed": -1,
            },
        )
        assert r_second.status_code == 200
        body2 = r_second.json()
        assert body2.get("cancelled") is not True
        assert len(body2["images"]) == 1
        assert body2["parsed_info"]["seed"] >= 1
    finally:
        mgr.unload_and_stop()
        gpu_coordinator.reset()
