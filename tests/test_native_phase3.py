"""Comprehensive Phase 3 tests: GPU Coordinator, Native Prompt/PNG Info, Face Detailer blending,
Persistent Gallery, Native Engine IPC (mock worker subprocess), Eval Lab, and Save Active Model integration.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.eval_lab import EvalLabManager
from app.services.gallery_store import gallery_store
from app.services.gpu_coordinator import GpuBusyError, GpuCoordinator, gpu_coordinator
from app.services.native_engine import NativeEngineManager, native_engine
from app.services.native_prompt import (
    blend_face_crop_feathered,
    build_a1111_parameters,
    embed_png_parameters,
    extract_loras_and_clean_prompt,
    parse_weighted_prompt,
    to_compel_prompt,
)
from app.services.png_info import extract_png_parameters, parse_a1111_parameters


def _make_png_bytes(color=(120, 140, 180), size=(64, 64)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. GPU Coordinator State Transitions & 409 Blocking
# ---------------------------------------------------------------------------

def test_gpu_coordinator_handoff_and_blocking():
    coord = GpuCoordinator()
    unloaded = []
    coord.register_native_unloader(lambda: unloaded.append("unloaded"))

    st = coord.acquire_native("RealTastic_Pro_V2.safetensors")
    assert st["owner"] == "native"

    # Switching to training must automatically unload native (0 MB VRAM)
    st2 = coord.acquire_for_heavy_task("training", detail="my-lora")
    assert st2["owner"] == "training"
    assert unloaded == ["unloaded"]

    # Native generation must be blocked while training is active
    with pytest.raises(GpuBusyError) as exc_info:
        coord.acquire_native("RealTastic_Pro_V2.safetensors")
    assert exc_info.value.owner == "training"
    assert "Kohya training" in str(exc_info.value)

    coord.release_heavy_task("training")
    assert coord.get_status()["owner"] == "idle"

    # Same for JoyCaption captioning
    coord.acquire_native("RealTastic_Pro_V2.safetensors")
    coord.acquire_for_heavy_task("captioning", detail="my-lora")
    assert len(unloaded) == 2
    with pytest.raises(GpuBusyError) as exc_cap:
        coord.acquire_native("RealTastic_Pro_V2.safetensors")
    assert exc_cap.value.owner == "captioning"

    coord.release_heavy_task("captioning")
    assert coord.acquire_native("RealTastic_Pro_V2.safetensors")["owner"] == "native"
    coord.release_native()
    assert coord.get_status()["owner"] == "idle"


# ---------------------------------------------------------------------------
# 2. Prompt Weighting, <lora:> Extraction & BREAK Parsing
# ---------------------------------------------------------------------------

def test_extract_loras_and_clean_prompt_dedup():
    prompt = "masterpiece, (sharp eyes:1.25), <lora:char_e08:0.8>, portrait <lora:Style_V2:0.5:0.4>"
    cleaned, loras = extract_loras_and_clean_prompt(
        prompt,
        extra_loras=[
            {"name": "char_e08", "weight": 0.9},  # duplicate (case-insensitive) should not double-apply
            {"name": "detail_tweaker", "weight": 0.35},
        ],
    )
    assert "<lora:" not in cleaned
    assert "masterpiece" in cleaned
    assert "(sharp eyes:1.25)" in cleaned
    assert len(loras) == 3
    assert loras[0] == {"name": "char_e08", "weight": 0.8}
    assert loras[1] == {"name": "Style_V2", "weight": 0.5, "te_weight": 0.4}
    assert loras[2] == {"name": "detail_tweaker", "weight": 0.35}


def test_parse_weighted_prompt_and_break():
    chunks = parse_weighted_prompt("(dramatic lighting:1.3), ((sharp focus)), [blur] BREAK portrait outdoors")
    assert len(chunks) == 2
    first = dict(chunks[0])
    assert any("dramatic lighting" in k and abs(v - 1.3) < 1e-4 for k, v in first.items())
    assert any("sharp focus" in k and abs(v - 1.21) < 1e-3 for k, v in first.items())
    assert any("blur" in k and abs(v - (1.0 / 1.1)) < 1e-3 for k, v in first.items())
    compel_str = to_compel_prompt("(dramatic lighting:1.3), portrait")
    assert "(dramatic lighting)1.3" in compel_str


# ---------------------------------------------------------------------------
# 3. A1111 PNG Info Serialization & Full Round-Trip Parsing
# ---------------------------------------------------------------------------

def test_a1111_png_info_round_trip():
    params_text = build_a1111_parameters(
        prompt="cinematic portrait of ohwx woman, natural light",
        negative_prompt="lowres, blurry, watermark",
        steps=28,
        sampler="Euler a",
        scheduler="Karras",
        cfg_scale=6.5,
        seed=424242,
        width=1248,
        height=1728,
        model="RealTastic_Pro_V2",
        clip_skip=2,
        vae="sdxl_vae.safetensors",
        enable_hr=True,
        hr_scale=1.5,
        hr_steps=12,
        hr_upscaler="4x-UltraSharp",
        hr_cfg=5.0,
        denoising_strength=0.35,
        enable_face_detailer=True,
        face_denoise=0.4,
        face_steps=16,
        loras=[{"name": "char_e08", "weight": 0.8}],
        engine="Plinth Native",
    )
    img = Image.new("RGB", (64, 64), (80, 90, 100))
    png_bytes = embed_png_parameters(img, params_text)

    extracted = extract_png_parameters(png_bytes)
    assert extracted is not None
    parsed = parse_a1111_parameters(extracted)

    assert "cinematic portrait of ohwx woman" in parsed["prompt"]
    assert parsed["negative_prompt"] == "lowres, blurry, watermark"
    assert parsed["steps"] == 28
    assert parsed["sampler"] == "Euler a"
    assert parsed["scheduler"] == "Karras"
    assert parsed["cfg_scale"] == 6.5
    assert parsed["seed"] == 424242
    assert parsed["width"] == 1248
    assert parsed["height"] == 1728
    assert parsed["model"] == "RealTastic_Pro_V2"
    assert parsed["clip_skip"] == 2
    assert parsed["vae"] == "sdxl_vae.safetensors"
    assert parsed["enable_hr"] is True
    assert parsed["hr_scale"] == 1.5
    assert parsed["hr_second_pass_steps"] == 12
    assert parsed["hr_upscaler"] == "4x-UltraSharp"
    assert parsed["hr_cfg"] == 5.0
    assert parsed["denoising_strength"] == 0.35
    assert parsed["loras"] == [{"name": "char_e08", "weight": 0.8}]
    assert parsed["extra"].get("Engine") == "Plinth Native"


# ---------------------------------------------------------------------------
# 4. Face Detailer Feathered Alpha-Mask Blending Math
# ---------------------------------------------------------------------------

def test_face_detailer_feathered_blend_math():
    base_img = Image.new("RGB", (120, 120), (20, 30, 40))
    refined_crop = Image.new("RGB", (64, 64), (220, 180, 160))
    blended = blend_face_crop_feathered(base_img, refined_crop, (30, 30, 90, 90), feather_ratio=0.2)

    assert blended.size == (120, 120)
    # Far outside box must remain exact base pixel
    assert blended.getpixel((5, 5)) == (20, 30, 40)
    assert blended.getpixel((115, 115)) == (20, 30, 40)
    # Center of box must adopt refined color
    center = blended.getpixel((60, 60))
    assert center[0] > 200 and center[1] > 160
    # Edge of box (feather transition) must stay close to base (smooth seam, no hard cut)
    edge = blended.getpixel((30, 60))
    assert edge[0] < center[0]
    assert edge[0] < 120


# ---------------------------------------------------------------------------
# 5. Persistent Gallery CRUD, Search/Filter & Reuse Settings Payload
# ---------------------------------------------------------------------------

def test_persistent_gallery_crud_and_search(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    client = TestClient(app)

    item1 = gallery_store.save_item(
        image_bytes=_make_png_bytes((200, 100, 50)),
        recipe={
            "checkpoint": "RealTastic_Pro_V2.safetensors",
            "vae": "sdxl_vae.safetensors",
            "prompt": "sunlit editorial portrait of alice",
            "negative_prompt": "blurry",
            "loras": [{"name": "alice_e08", "weight": 0.85}],
            "sampler_name": "Euler a",
            "scheduler": "Karras",
            "steps": 28,
            "cfg_scale": 6.5,
            "clip_skip": 2,
            "width": 832,
            "height": 1152,
            "seed": 1111,
            "enable_hr": True,
            "hr_scale": 1.5,
            "hr_upscaler": "Latent",
            "hr_second_pass_steps": 10,
            "denoising_strength": 0.35,
            "hr_cfg": 5.5,
            "enable_face_detailer": True,
        },
        engine="native",
        label="Generated",
    )
    item2 = gallery_store.save_item(
        image_bytes=_make_png_bytes((40, 80, 200)),
        recipe={
            "checkpoint": "PonyDiffusion_V6.safetensors",
            "prompt": "cyberpunk neon street rain",
            "loras": [{"name": "neon_style", "weight": 0.7}],
            "seed": 2222,
            "width": 1024,
            "height": 1024,
        },
        engine="forge",
        label="Generated",
    )

    # Search by prompt
    r_q = client.get("/api/gallery", params={"q": "editorial"})
    assert r_q.status_code == 200
    assert r_q.json()["total"] == 1
    assert r_q.json()["items"][0]["id"] == item1["id"]

    # Filter by LoRA
    r_l = client.get("/api/gallery", params={"lora": "neon_style"})
    assert r_l.status_code == 200
    assert r_l.json()["total"] == 1
    assert r_l.json()["items"][0]["id"] == item2["id"]

    # Filter by engine
    r_e = client.get("/api/gallery", params={"engine": "native"})
    assert r_e.status_code == 200
    assert r_e.json()["total"] == 1

    # Get single item & verify full Reuse Settings recipe
    r_get = client.get(f"/api/gallery/{item1['id']}")
    assert r_get.status_code == 200
    recipe = r_get.json()["recipe"]
    assert recipe["checkpoint"] == "RealTastic_Pro_V2.safetensors"
    assert recipe["vae"] == "sdxl_vae.safetensors"
    assert recipe["loras"] == [{"name": "alice_e08", "weight": 0.85}]
    assert recipe["enable_face_detailer"] is True
    assert recipe["hr_cfg"] == 5.5

    # Serve PNG file
    r_file = client.get(item1["url"])
    assert r_file.status_code == 200
    assert r_file.headers["content-type"] == "image/png"

    # Reject path traversal
    assert gallery_store.get_file_path("../escape.png") is None

    # Delete item
    r_del = client.delete(f"/api/gallery/{item1['id']}")
    assert r_del.status_code == 200
    assert client.get(f"/api/gallery/{item1['id']}").status_code == 404


# ---------------------------------------------------------------------------
# 6. Native Engine IPC Manager Tested with Lightweight Mock Worker Subprocess
# ---------------------------------------------------------------------------

def _write_mock_worker(path: Path) -> Path:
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

        def make_b64(color, size=(64, 64)):
            buf = io.BytesIO()
            Image.new("RGB", size, color).save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")

        def preview_b64():
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), (90, 120, 150)).save(buf, format="JPEG")
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        emit({"type": "ready", "vram": {"cuda": True, "allocated_mb": 128, "reserved_mb": 256, "total_mb": 24576}})

        loaded = None
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            rid = msg.get("id")
            cmd = msg.get("cmd")
            if cmd == "load":
                loaded = msg["checkpoint_path"]
                emit({"type": "response", "id": rid, "ok": True, "loaded_checkpoint": loaded, "arch": "sdxl", "vram": {"cuda": True, "allocated_mb": 6500, "reserved_mb": 7000, "total_mb": 24576}})
            elif cmd == "txt2img":
                loaded = msg["checkpoint_path"]
                steps = int(msg.get("steps", 4))
                cancelled = False
                for s in range(1, steps + 1):
                    if os.path.exists(args.cancel_flag):
                        cancelled = True
                        break
                    emit({"type": "progress", "phase": "base", "current_step": s, "total_steps": steps, "percent": round(s / steps * 100, 1), "preview": preview_b64()})
                    if msg.get("prompt") == "SLOW_CANCEL_TEST":
                        time.sleep(0.08)
                if cancelled:
                    emit({"type": "response", "id": rid, "ok": False, "cancelled": True, "error": "Generation cancelled by user."})
                else:
                    seed = int(msg.get("seed", 1234))
                    if seed < 0:
                        seed = 7777
                    emit({"type": "response", "id": rid, "ok": True, "result": {"images": [make_b64((180, 120, 90))], "all_seeds": [seed], "seed": seed, "infotexts": ["mock params"], "notes": [], "arch": "sdxl"}})
            elif cmd == "hires_fix":
                w = int(round(64 * float(msg.get("hr_scale", 1.5))))
                emit({"type": "progress", "phase": "hires", "current_step": 1, "total_steps": 1, "percent": 100.0})
                emit({"type": "response", "id": rid, "ok": True, "result": {"images": [make_b64((200, 160, 120), (w, w))], "all_seeds": [int(msg.get("seed", 1234))], "seed": int(msg.get("seed", 1234)), "infotexts": ["mock hr"], "target_width": w, "target_height": w}})
            elif cmd == "shutdown":
                emit({"type": "response", "id": rid, "ok": True, "shutdown": True})
                break
        """
    )
    path.write_text(code.lstrip(), encoding="utf-8")
    return path


def test_native_engine_ipc_lifecycle_and_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    ckpt_dir = tmp_path / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fake_ckpt = ckpt_dir / "RealTastic_Pro_V2.safetensors"
    fake_ckpt.write_bytes(b"fake")

    mock_script = _write_mock_worker(tmp_path / "mock_worker.py")
    mgr = NativeEngineManager(worker_cmd=[sys.executable, "-u", str(mock_script)])

    try:
        gpu_coordinator.reset()
        # 1. Load
        st = mgr.load_model("RealTastic_Pro_V2.safetensors")
        assert st["running"] is True
        assert st["loaded_checkpoint_name"] == "RealTastic_Pro_V2.safetensors"
        assert st["vram"]["allocated_mb"] == 6500

        # 2. Generate with live progress & preview
        res = mgr.txt2img({"checkpoint": "RealTastic_Pro_V2.safetensors", "prompt": "portrait", "steps": 3, "seed": 999})
        assert len(res["images"]) == 1
        assert res["seed"] == 999
        prog = mgr.get_progress()
        assert prog["percent"] == 100.0
        assert prog["preview"] and prog["preview"].startswith("data:image/jpeg;base64,")

        # 3. Hires Fix
        hr = mgr.hires_fix({"checkpoint": "RealTastic_Pro_V2.safetensors", "image_b64": res["images"][0], "hr_scale": 1.5, "seed": 999})
        assert hr["target_width"] == 96
        assert len(hr["images"]) == 1

        # 4. Mid-step cancel
        import threading

        cancel_err = []

        def _run_slow():
            try:
                mgr.txt2img({"checkpoint": "RealTastic_Pro_V2.safetensors", "prompt": "SLOW_CANCEL_TEST", "steps": 25, "seed": 1})
            except InterruptedError as exc:
                cancel_err.append(str(exc))

        t = threading.Thread(target=_run_slow)
        t.start()
        time.sleep(0.15)
        mgr.interrupt()
        t.join(timeout=5.0)
        assert cancel_err, "Expected InterruptedError on mid-step cancel"

        # 5. Unload frees VRAM cleanly
        u = mgr.unload_and_stop()
        assert u["state"] == "stopped"
        assert u["vram_allocated_mb"] == 0
        assert mgr.get_status()["running"] is False
    finally:
        mgr.unload_and_stop()
        gpu_coordinator.reset()


def test_native_http_route_blocks_during_training_409(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    ckpt_dir = tmp_path / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "RealTastic_Pro_V2.safetensors").write_bytes(b"fake")

    client = TestClient(app)
    # Temporarily force training owner
    gpu_coordinator.register_live_checker("training", lambda: True)
    gpu_coordinator.acquire_for_heavy_task("training", detail="test-proj")
    try:
        r = client.post(
            "/api/native/txt2img",
            json={"checkpoint": "RealTastic_Pro_V2.safetensors", "prompt": "test"},
        )
        assert r.status_code == 409
        assert "Kohya training" in r.json()["detail"]
    finally:
        gpu_coordinator.register_live_checker("training", lambda: False)
        gpu_coordinator.reset()


# ---------------------------------------------------------------------------
# 7. Epoch x Weight Matrix & Prompt Stress-Test Orchestration
# ---------------------------------------------------------------------------

def test_eval_lab_epoch_weight_grid_and_stress_test(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    png_b64 = base64.b64encode(_make_png_bytes((150, 110, 90), (64, 96))).decode("ascii")
    calls = []

    def fake_gen(engine, payload):
        calls.append((engine, payload.get("loras"), payload.get("prompt")))
        return {"images": [png_b64], "seed": payload["seed"], "infotexts": ["mock"]}

    lab = EvalLabManager(generate_fn=fake_gen)

    # Epoch x Weight Matrix (2 epochs x 3 weights = 6 cells)
    job = lab.start_epoch_weight_grid(
        {
            "engine": "native",
            "checkpoint": "RealTastic_Pro_V2.safetensors",
            "prompt": "editorial portrait",
            "seed": 555,
            "epochs": [{"name": "char_e04"}, {"name": "char_e08"}],
            "weights": [0.6, 0.8, 1.0],
        }
    )
    deadline = time.time() + 10.0
    while time.time() < deadline:
        cur = lab.get_job(job["id"])
        if cur["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    done = lab.get_job(job["id"])
    assert done["status"] == "completed"
    assert done["total_cells"] == 6
    assert len(done["cells"]) == 6
    assert done["grid_image_url"] is not None

    # Prompt Stress-Test (3 prompts)
    sjob = lab.start_prompt_stress_test(
        {
            "engine": "native",
            "checkpoint": "RealTastic_Pro_V2.safetensors",
            "lora_name": "char_e08",
            "lora_weight": 0.8,
            "trigger_prefix": "ohwx woman",
            "seed": 777,
            "prompts": [
                {"label": "Portrait", "prompt": "close-up portrait"},
                {"label": "Full Body", "prompt": "full body standing"},
                {"label": "Dramatic", "prompt": "chiaroscuro rim light"},
            ],
        }
    )
    deadline = time.time() + 10.0
    while time.time() < deadline:
        cur = lab.get_job(sjob["id"])
        if cur["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    sdone = lab.get_job(sjob["id"])
    assert sdone["status"] == "completed"
    assert len(sdone["cells"]) == 3
    assert sdone["cells"][0]["prompt"].startswith("ohwx woman, ")


# ---------------------------------------------------------------------------
# 8. Save Current Active Model Reads Native Engine State When Native Active
# ---------------------------------------------------------------------------

def test_save_active_model_reads_native_state(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    ckpt_dir = tmp_path / "models" / "checkpoints"
    vae_dir = tmp_path / "models" / "vae"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vae_dir.mkdir(parents=True, exist_ok=True)

    ckpt_file = ckpt_dir / "RealTastic_Pro_V2.safetensors"
    vae_file = vae_dir / "sdxl_vae.safetensors"
    ckpt_file.write_bytes(b"fake")
    vae_file.write_bytes(b"fake")

    client = TestClient(app)
    r_sel = client.post("/api/engine/select", json={"engine": "native"})
    assert r_sel.status_code == 200
    assert r_sel.json()["engine"] == "native"

    monkeypatch.setattr(
        native_engine,
        "get_status",
        lambda: {
            "running": True,
            "state": "idle",
            "loaded_checkpoint": str(ckpt_file),
            "loaded_checkpoint_name": ckpt_file.name,
            "loaded_vae": str(vae_file),
            "loaded_modules": [str(vae_file)],
            "arch": "sdxl",
            "vram": {"cuda": True, "allocated_mb": 6500},
        },
    )

    r_act = client.get("/api/merge/active-model")
    assert r_act.status_code == 200
    data = r_act.json()
    assert data["engine"] == "native"
    assert data["native_loaded"] is True
    assert data["has_active_model"] is True
    assert data["checkpoint_path"] == str(ckpt_file.resolve())
    assert any(o["filename"] == "sdxl_vae.safetensors" for o in data["overrides"])

    # Restore default forge engine
    client.post("/api/engine/select", json={"engine": "forge"})
