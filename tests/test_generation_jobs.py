"""Regression tests for async Plinth Native generation jobs, torch.compile safety, and HTML error sanitization."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services import generation_jobs as gj_mod
from app.services.generation_jobs import NativeGenerationJobManager
from app.services.native_worker import NativeWorker


def _make_png_b64(width: int = 32, height: int = 32, color: tuple[int, int, int] = (40, 90, 160)) -> str:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _wait_for_terminal(client: TestClient, job_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    last: dict[str, Any] = {}
    while time.time() < deadline:
        resp = client.get(f"/api/native/jobs/{job_id}")
        assert resp.status_code == 200
        last = resp.json()
        if last.get("status") not in ("queued", "running"):
            return last
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s; last={last}")


def test_async_txt2img_job_lifecycle_and_404(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mgr = NativeGenerationJobManager()
    monkeypatch.setattr(gj_mod, "generation_job_manager", mgr)
    from app import routes_native

    monkeypatch.setattr(routes_native, "generation_job_manager", mgr)
    monkeypatch.setattr(gj_mod, "record_generate_active_state", lambda **kw: None)

    png_b64 = _make_png_b64(64, 64)
    started_ev = threading.Event()
    release_ev = threading.Event()

    def fake_txt2img(payload: dict[str, Any]) -> dict[str, Any]:
        started_ev.set()
        release_ev.wait(timeout=3.0)
        return {
            "images": [png_b64],
            "all_seeds": [12345],
            "seed": 12345,
            "infotexts": ["test prompt"],
            "notes": [],
            "checkpoint_path": str(tmp_path / "test_ckpt.safetensors"),
            "vae_path": None,
            "module_paths": [],
        }

    monkeypatch.setattr(gj_mod.native_engine, "txt2img", fake_txt2img)
    monkeypatch.setattr(
        gj_mod.native_engine,
        "get_progress",
        lambda: {"active": True, "phase": "base", "current_step": 5, "total_steps": 20, "percent": 25.0, "preview": None, "message": "Step 5/20"},
    )
    monkeypatch.setattr(
        gj_mod.gallery_store,
        "save_item",
        lambda **kw: {
            "id": "gal_1",
            "filename": "gal_1.png",
            "url": "/api/gallery/file/gal_1.png",
            "thumb_url": "/api/gallery/thumb/gal_1.png",
            "width": 64,
            "height": 64,
        },
    )

    client = TestClient(app)

    # Unknown job returns 404
    assert client.get("/api/native/jobs/does_not_exist").status_code == 404

    # Start job returns immediately with job_id
    r_start = client.post("/api/native/txt2img/jobs", json={"prompt": "a cat", "width": 64, "height": 64})
    assert r_start.status_code == 200
    body = r_start.json()
    job_id = body["job_id"]
    assert body["kind"] == "txt2img"
    assert body["status"] in ("queued", "running")

    # While running, poll returns live progress_info
    assert started_ev.wait(timeout=2.0)
    r_mid = client.get(f"/api/native/jobs/{job_id}")
    assert r_mid.status_code == 200
    mid = r_mid.json()
    assert mid["status"] == "running"
    assert mid["progress_info"]["phase"] == "base"
    assert mid["progress_info"]["state"]["sampling_step"] == 5

    # Let job complete
    release_ev.set()
    done = _wait_for_terminal(client, job_id)
    assert done["status"] == "completed"
    res = done["result"]
    assert res["engine"] == "native"
    assert res["images"] == [png_b64]
    assert res["parsed_info"]["seed"] == 12345
    assert len(res["gallery"]) == 1
    assert res["gallery"][0]["id"] == "gal_1"


def test_async_txt2img_error_and_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = NativeGenerationJobManager()
    monkeypatch.setattr(gj_mod, "generation_job_manager", mgr)
    from app import routes_native

    monkeypatch.setattr(routes_native, "generation_job_manager", mgr)
    monkeypatch.setattr(gj_mod, "record_generate_active_state", lambda **kw: None)

    def failing_txt2img(_payload: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(gj_mod.native_engine, "txt2img", failing_txt2img)
    client = TestClient(app)

    r_start = client.post("/api/native/txt2img/jobs", json={"prompt": "boom"})
    assert r_start.status_code == 200
    done = _wait_for_terminal(client, r_start.json()["job_id"])
    assert done["status"] == "failed"
    assert "CUDA out of memory" in done["error"]

    # Now test cancel path
    interrupted: list[bool] = []
    started = threading.Event()
    cancelled = threading.Event()

    def cancellable_txt2img(_payload: dict[str, Any]) -> dict[str, Any]:
        started.set()
        cancelled.wait(timeout=3.0)
        raise InterruptedError("Generation cancelled by user.")

    def fake_interrupt() -> dict[str, Any]:
        interrupted.append(True)
        cancelled.set()
        return {"ok": True}

    monkeypatch.setattr(gj_mod.native_engine, "txt2img", cancellable_txt2img)
    monkeypatch.setattr(gj_mod.native_engine, "interrupt", fake_interrupt)

    r_start2 = client.post("/api/native/txt2img/jobs", json={"prompt": "stop me"})
    assert r_start2.status_code == 200
    jid2 = r_start2.json()["job_id"]
    assert started.wait(timeout=2.0)

    r_cancel = client.post(f"/api/native/jobs/{jid2}/cancel")
    assert r_cancel.status_code == 200
    assert interrupted == [True]
    done2 = _wait_for_terminal(client, jid2)
    assert done2["status"] == "cancelled"
    assert done2["cancelled"] is True


def test_async_hires_fix_job_lifecycle_and_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mgr = NativeGenerationJobManager()
    monkeypatch.setattr(gj_mod, "generation_job_manager", mgr)
    from app import routes_native

    monkeypatch.setattr(routes_native, "generation_job_manager", mgr)
    png_b64 = _make_png_b64(128, 128)

    def fake_hires_fix(_body: dict[str, Any]) -> dict[str, Any]:
        return {
            "images": [png_b64],
            "seed": 42,
            "infotexts": ["hr prompt"],
            "notes": [],
            "target_width": 128,
            "target_height": 128,
            "checkpoint_path": str(tmp_path / "ckpt.safetensors"),
            "vae_path": None,
            "module_paths": [],
        }

    monkeypatch.setattr(gj_mod.native_engine, "hires_fix", fake_hires_fix)
    monkeypatch.setattr(
        gj_mod.gallery_store,
        "save_item",
        lambda **kw: {
            "id": "hr_1",
            "filename": "hr_1.png",
            "url": "/api/gallery/file/hr_1.png",
            "thumb_url": "/api/gallery/thumb/hr_1.png",
            "width": 128,
            "height": 128,
        },
    )

    client = TestClient(app)

    # Missing image_b64 -> immediate 400
    assert client.post("/api/native/hires-fix/jobs", json={"hr_scale": 2.0}).status_code == 400

    # Valid hires-fix job -> completes cleanly
    r_start = client.post(
        "/api/native/hires-fix/jobs",
        json={"image_b64": "data:image/png;base64," + png_b64, "hr_scale": 2.0, "seed": 42},
    )
    assert r_start.status_code == 200
    done = _wait_for_terminal(client, r_start.json()["job_id"])
    assert done["status"] == "completed"
    res = done["result"]
    assert res["target_width"] == 128
    assert res["target_height"] == 128
    assert res["images"] == [png_b64]
    assert res["gallery"][0]["id"] == "hr_1"


def test_torch_compile_safe_on_lora_swap_and_unload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    compile_calls: list[tuple[str, Any]] = []
    dynamo_resets: list[bool] = []

    def fake_compile(mod: Any, mode: str = "default", dynamic: Any = None) -> Any:
        compile_calls.append((mode, dynamic))
        return types.SimpleNamespace(is_compiled=True, wrapped=mod)

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None, ipc_collect=lambda: None),
        compile=fake_compile,
        _dynamo=types.SimpleNamespace(reset=lambda: dynamo_resets.append(True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    lora_file = tmp_path / "style.safetensors"
    lora_file.write_bytes(b"fake-lora")

    orig_unet = types.SimpleNamespace(name="eager_unet")
    pipe = types.SimpleNamespace(
        unet=orig_unet,
        load_lora_weights=lambda *a, **kw: None,
        set_adapters=lambda *a, **kw: None,
        fuse_lora=lambda: None,
        unfuse_lora=lambda: None,
        delete_adapters=lambda *a, **kw: None,
        unload_lora_weights=lambda: None,
    )
    img2img_pipe = types.SimpleNamespace(unet=orig_unet)

    worker = NativeWorker(cancel_flag_path="")
    worker.pipe = pipe
    worker.img2img_pipe = img2img_pipe

    worker._sync_torch_compile(True)
    assert compile_calls == [("default", True)]
    assert worker.img2img_pipe.unet is orig_unet

    # LoRA swap uncompiles (resetting dynamo), fuses LoRA on eager UNet, and recompiles safely
    worker._sync_loras([{"name": "style", "path": str(lora_file), "weight": 0.8}])
    assert worker.unet_compiled is True
    assert worker.img2img_pipe.unet is orig_unet
    assert len(dynamo_resets) >= 1

    # Unload restores eager UNet and resets dynamo
    resets_before = len(dynamo_resets)
    worker._unload()
    assert worker.unet_compiled is False
    assert len(dynamo_resets) == resets_before + 1


def test_frontend_html_error_sanitization() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    app_js_path = repo_root / "app" / "static" / "app.js"
    node_script = r"""
const fs = require("fs");
const vm = require("vm");
const src = fs.readFileSync(process.argv[1], "utf8");
const start = src.indexOf("function formatHttpErrorMessage(");
const end = src.indexOf("\n}\nif (typeof window !== \"undefined\")", start);
if (start < 0 || end < 0) throw new Error("formatHttpErrorMessage not found");
const fnSrc = src.slice(start, end + 2);
const m = [fnSrc];
if (!m) throw new Error("formatHttpErrorMessage not found");
const ctx = {};
vm.runInNewContext(m[0] + "; globalThis.fn = formatHttpErrorMessage;", ctx);
const fn = ctx.fn;

const cf524 = "<!DOCTYPE html><html><head><title>example.proxy.runpod.net | 524: A timeout occurred</title></head><body>Cloudflare 524</body></html>";
const cf502 = "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head><body>Bad Gateway</body></html>";
const html500 = "<html><head><title>Internal Server Error</title></head><body><div>Boom</div></body></html>";

const out = {
  cf524: fn(524, cf524, "fallback"),
  cf502: fn(502, cf502, "fallback"),
  cf522: fn(522, "<!DOCTYPE html><html><body>Connection timed out</body></html>", "fallback"),
  html500: fn(500, html500, "fallback"),
  plain: fn(400, "Checkpoint not found", "fallback"),
};
console.log(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "-e", node_script, str(app_js_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert "524" in out["cf524"] and "<html" not in out["cf524"].lower() and "<!doctype" not in out["cf524"].lower()
    assert "502" in out["cf502"] and "<html" not in out["cf502"].lower()
    assert "522" in out["cf522"] and "<html" not in out["cf522"].lower()
    assert "Internal Server Error" in out["html500"] and "<div" not in out["html500"].lower()
    assert out["plain"] == "Checkpoint not found"
