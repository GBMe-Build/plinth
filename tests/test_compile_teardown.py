"""Regression tests: torch.compile toggle-off and Clear VRAM must never leave a poisoned worker."""

from __future__ import annotations

import os
import sys
import textwrap
import types
from pathlib import Path
from typing import Any

import pytest

from app.services.gpu_coordinator import gpu_coordinator
from app.services.native_engine import NativeEngineManager
from app.services.native_worker import NativeWorker


def _write_mock_worker(path: Path, log_path: Path) -> Path:
    code = textwrap.dedent(
        f'''
        import json, os, sys
        LOG = {str(log_path)!r}
        sys.stdout.write(json.dumps({{"type": "ready"}}) + "\\n")
        sys.stdout.flush()
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            with open(LOG, "a") as fh:
                fh.write(json.dumps({{"pid": os.getpid(), "cmd": msg.get("cmd"), "torch_compile": bool(msg.get("torch_compile", False)), "checkpoint": msg.get("checkpoint_path")}}) + "\\n")
            rid = msg.get("id")
            cmd = msg.get("cmd")
            if cmd in ("txt2img", "hires_fix"):
                sys.stdout.write(json.dumps({{"type": "response", "id": rid, "ok": True, "result": {{"images": [], "all_seeds": [1], "seed": 1, "infotexts": [], "arch": "sdxl"}}}}) + "\\n")
            elif cmd == "load":
                sys.stdout.write(json.dumps({{"type": "response", "id": rid, "ok": True, "arch": "sdxl"}}) + "\\n")
            else:
                sys.stdout.write(json.dumps({{"type": "response", "id": rid, "ok": True}}) + "\\n")
            sys.stdout.flush()
        '''
    )
    path.write_text(code, encoding="utf-8")
    return path


def _log(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    import json

    return [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # Zombie processes are dead for our purposes
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    ckpt_dir = tmp_path / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "modelA.safetensors").write_bytes(b"fake")
    (ckpt_dir / "modelB.safetensors").write_bytes(b"fake")
    log_path = tmp_path / "worker_log.jsonl"
    mock = _write_mock_worker(tmp_path / "mock_worker.py", log_path)
    mgr = NativeEngineManager(worker_cmd=[sys.executable, "-u", str(mock)])
    gpu_coordinator.reset()
    try:
        yield mgr, log_path
    finally:
        mgr.unload_and_stop()
        gpu_coordinator.reset()


def test_compile_on_then_off_recycles_worker_process(engine) -> None:
    mgr, log_path = engine
    mgr.txt2img({"checkpoint": "modelA.safetensors", "prompt": "a", "torch_compile": True})
    pid_compiled = mgr._proc.pid
    assert mgr._worker_used_compile is True

    # Still compiled: same process is reused
    mgr.txt2img({"checkpoint": "modelA.safetensors", "prompt": "b", "torch_compile": True})
    assert mgr._proc.pid == pid_compiled

    # Toggle off -> worker process is recycled before the uncompiled generation runs
    mgr.txt2img({"checkpoint": "modelA.safetensors", "prompt": "c", "torch_compile": False})
    pid_after = mgr._proc.pid
    assert pid_after != pid_compiled
    assert not _alive(pid_compiled), "compiled worker process must be terminated"
    assert mgr._worker_used_compile is False
    entries = _log(log_path)
    assert entries[-1]["pid"] == pid_after and entries[-1]["torch_compile"] is False

    # Subsequent uncompiled generations keep the fresh worker (no needless restarts)
    mgr.txt2img({"checkpoint": "modelA.safetensors", "prompt": "d"})
    assert mgr._proc.pid == pid_after
    assert mgr._worker_restarts_after_compile == 1


def test_compile_on_then_clear_vram_then_generate_uncompiled(engine) -> None:
    mgr, log_path = engine
    mgr.hires_fix({"checkpoint": "modelA.safetensors", "image_b64": "AAAA", "torch_compile": True})
    pid_compiled = mgr._proc.pid
    assert mgr._worker_used_compile is True

    res = mgr.unload_and_stop()
    assert res["ok"] is True and res["state"] == "stopped"
    assert pid_compiled in res["killed_pids"]
    assert not _alive(pid_compiled)
    assert mgr._proc is None
    assert mgr._worker_used_compile is False
    assert mgr.get_status()["running"] is False

    mgr.txt2img({"checkpoint": "modelA.safetensors", "prompt": "after unload", "torch_compile": False})
    assert mgr._proc is not None and mgr._proc.pid != pid_compiled
    assert _log(log_path)[-1]["torch_compile"] is False
    # Cancel flag from unload's interrupt must not leak into the next generation
    assert not os.path.exists(mgr._cancel_flag_path)


def test_compile_off_recycle_does_not_cancel_next_generation(engine) -> None:
    mgr, _ = engine
    mgr.txt2img({"checkpoint": "modelA.safetensors", "prompt": "a", "torch_compile": True})
    mgr.hires_fix({"checkpoint": "modelA.safetensors", "image_b64": "AAAA", "torch_compile": False})
    assert not os.path.exists(mgr._cancel_flag_path)
    assert mgr.get_status()["state"] == "idle"
    assert mgr._worker_restarts_after_compile == 1


def test_checkpoint_swap_while_compiled_keeps_worker_until_compile_off(engine) -> None:
    mgr, log_path = engine
    mgr.txt2img({"checkpoint": "modelA.safetensors", "prompt": "a", "torch_compile": True})
    pid = mgr._proc.pid
    mgr.txt2img({"checkpoint": "modelB.safetensors", "prompt": "b", "torch_compile": True})
    assert mgr._proc.pid == pid
    assert _log(log_path)[-1]["checkpoint"].endswith("modelB.safetensors")
    mgr.txt2img({"checkpoint": "modelB.safetensors", "prompt": "c", "torch_compile": False})
    assert mgr._proc.pid != pid
    assert not _alive(pid)


def test_never_compiled_worker_is_not_recycled(engine) -> None:
    mgr, _ = engine
    mgr.txt2img({"checkpoint": "modelA.safetensors", "prompt": "a"})
    pid = mgr._proc.pid
    mgr.txt2img({"checkpoint": "modelA.safetensors", "prompt": "b", "torch_compile": False})
    assert mgr._proc.pid == pid
    assert mgr._worker_restarts_after_compile == 0


# ---------------------------------------------------------------------------
# In-process worker state safety
# ---------------------------------------------------------------------------


class _Compiled:
    """Mimics torch._dynamo OptimizedModule."""

    def __init__(self, mod: Any) -> None:
        self._orig_mod = mod


def _fake_torch(monkeypatch: pytest.MonkeyPatch, resets: list[bool]) -> None:
    def fake_compile(mod: Any, mode: str = "default", dynamic: Any = None) -> Any:
        return _Compiled(mod)

    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: None,
            ipc_collect=lambda: None,
            synchronize=lambda: None,
        ),
        compile=fake_compile,
        _dynamo=types.SimpleNamespace(reset=lambda: resets.append(True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)


def _worker_with_loras(events: list[str]) -> tuple[NativeWorker, Any, Any]:
    orig = types.SimpleNamespace(name="eager_unet")
    pipe = types.SimpleNamespace(
        unet=orig,
        load_lora_weights=lambda *a, **kw: events.append("load"),
        set_adapters=lambda *a, **kw: events.append("set"),
        fuse_lora=lambda: events.append("fuse"),
        unfuse_lora=lambda: events.append("unfuse"),
        delete_adapters=lambda *a, **kw: events.append("delete"),
        unload_lora_weights=lambda: events.append("unload"),
        to=lambda d: None,
    )
    img2img = types.SimpleNamespace(unet=orig)
    w = NativeWorker(cancel_flag_path="")
    w.pipe = pipe
    w.img2img_pipe = img2img
    return w, pipe, orig


def test_toggle_off_with_lora_change_never_recompiles(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    resets: list[bool] = []
    _fake_torch(monkeypatch, resets)
    events: list[str] = []
    w, pipe, orig = _worker_with_loras(events)
    l1 = tmp_path / "a.safetensors"
    l1.write_bytes(b"x")
    l2 = tmp_path / "b.safetensors"
    l2.write_bytes(b"y")

    w._sync_loras([{"name": "a", "path": str(l1), "weight": 1.0}], keep_compiled=True)
    w._sync_torch_compile(True)
    assert w.unet_compiled and isinstance(pipe.unet, _Compiled)
    assert w.compile_used_ever is True

    # Turn compile off AND change LoRA: must end eager, with no recompile in between
    compiles = {"n": 0}
    real = sys.modules["torch"].compile

    def counting(mod: Any, **kw: Any) -> Any:
        compiles["n"] += 1
        return real(mod, **kw)

    sys.modules["torch"].compile = counting
    w._sync_torch_compile(False)
    w._sync_loras([{"name": "b", "path": str(l2), "weight": 0.7}], keep_compiled=False)
    w._sync_torch_compile(False)
    assert compiles["n"] == 0
    assert w.unet_compiled is False
    assert pipe.unet is orig
    assert w.img2img_pipe.unet is orig
    assert w._uncompiled_unet is None
    assert w.loras_fused is True
    assert "unfuse" in events


def test_stale_compiled_wrapper_without_saved_ref_is_unwrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    resets: list[bool] = []
    _fake_torch(monkeypatch, resets)
    events: list[str] = []
    w, pipe, orig = _worker_with_loras(events)
    # Simulate inconsistent state: wrapper installed, flag set, saved eager ref lost
    pipe.unet = _Compiled(orig)
    w.img2img_pipe.unet = _Compiled(orig)
    w.unet_compiled = True
    w._uncompiled_unet = None

    w._sync_torch_compile(False)
    assert pipe.unet is orig
    assert w.img2img_pipe.unet is orig
    assert w.unet_compiled is False
    assert resets


def test_unload_after_compile_restores_eager_before_unfuse_and_clears_state(monkeypatch: pytest.MonkeyPatch) -> None:
    resets: list[bool] = []
    _fake_torch(monkeypatch, resets)
    events: list[str] = []
    w, pipe, orig = _worker_with_loras(events)
    seen_at_unfuse: list[Any] = []
    pipe.unfuse_lora = lambda: (events.append("unfuse"), seen_at_unfuse.append(pipe.unet))
    w.loaded_loras = {"lora_0_a": "/x/a.safetensors"}
    w.loras_fused = True
    w._sync_torch_compile(True)
    assert isinstance(pipe.unet, _Compiled)

    w._unload()
    assert seen_at_unfuse == [orig], "LoRA unfuse must run on the eager UNet"
    assert w.pipe is None and w.img2img_pipe is None
    assert w.unet_compiled is False and w._uncompiled_unet is None
    assert w.loaded_loras == {} and w.loras_fused is False
    assert w.loaded_checkpoint is None
    # Sticky process-level marker survives in-process unload (engine uses process recycle)
    assert w.compile_used_ever is True


def test_compile_failure_restores_eager_unet(monkeypatch: pytest.MonkeyPatch) -> None:
    resets: list[bool] = []
    _fake_torch(monkeypatch, resets)
    events: list[str] = []
    w, pipe, orig = _worker_with_loras(events)

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("inductor unavailable")

    sys.modules["torch"].compile = boom
    w._sync_torch_compile(True)
    assert w.unet_compiled is False
    assert pipe.unet is orig and w.img2img_pipe.unet is orig
    assert w._uncompiled_unet is None
