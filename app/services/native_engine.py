"""Plinth Native Engine Manager — persistent worker subprocess IPC, engine toggle state, and VRAM lifecycle."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Optional

from app.config import get_paths, get_workspace_root
from app.services.gpu_coordinator import gpu_coordinator
from app.services.native_prompt import extract_loras_and_clean_prompt

NATIVE_SAMPLERS = [
    "Euler a",
    "Euler",
    "DPM++ 2M",
    "DPM++ 2M SDE",
    "DPM++ SDE",
    "DDIM",
    "UniPC",
]

NATIVE_SCHEDULERS = [
    "Automatic",
    "Normal",
    "Karras",
    "Exponential",
    "SGM Uniform",
    "Polyexponential",
    "Beta",
    "AYS",
    "Simple",
]


_CACHED_NATIVE_PYTHON: Optional[str] = None


def find_native_python() -> str:
    """Locate the GPU Python interpreter with PyTorch/CUDA for Plinth Native workers."""
    global _CACHED_NATIVE_PYTHON
    env_py = os.environ.get("PLINTH_NATIVE_PYTHON", "").strip()
    if env_py and Path(env_py).is_file():
        return env_py
    if _CACHED_NATIVE_PYTHON and Path(_CACHED_NATIVE_PYTHON).is_file():
        return _CACHED_NATIVE_PYTHON

    candidates = [
        "/opt/conda/bin/python",
        "/usr/local/bin/python3",
        "/usr/local/bin/python",
        "/usr/bin/python3",
        shutil.which("python3") or "",
        "/venv/bin/python",
        "/venvs/kohya_ss/bin/python",
        "/workspace/kohya_ss/venv/bin/python",
        sys.executable,
    ]
    seen: set[str] = set()
    existing: list[str] = []
    for cand in candidates:
        if not cand or cand in seen or not Path(cand).is_file():
            continue
        seen.add(cand)
        existing.append(cand)

    # Prefer the first interpreter that actually has torch installed
    for cand in existing:
        try:
            r = subprocess.run(
                [cand, "-c", "import torch"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            if r.returncode == 0:
                _CACHED_NATIVE_PYTHON = cand
                return cand
        except Exception:
            continue

    return existing[0] if existing else sys.executable


class NativeEngineManager:
    """Manages engine selection ('forge' | 'native') and the persistent native_worker subprocess."""

    def __init__(self, worker_cmd: Optional[list[str]] = None) -> None:
        self._lock = threading.RLock()
        self._io_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._worker_cmd_override = worker_cmd
        self._cancel_flag_path: str = os.path.join(
            tempfile.gettempdir(), f"plinth_native_cancel_{os.getpid()}.flag"
        )
        self._state: str = "stopped"  # stopped | idle | busy | loading
        self._loaded_checkpoint: Optional[str] = None
        self._loaded_vae: Optional[str] = None
        self._loaded_modules: list[str] = []
        self._arch: str = "sdxl"
        self._vram: dict[str, Any] = {"cuda": False, "allocated_mb": 0, "reserved_mb": 0, "total_mb": 0}
        self._progress: dict[str, Any] = {
            "active": False,
            "phase": "idle",
            "current_step": 0,
            "total_steps": 0,
            "percent": 0.0,
            "preview": None,
            "message": "",
        }
        self._last_error: Optional[str] = None
        self._stderr_tail: deque[str] = deque(maxlen=200)
        self._stderr_thread: Optional[threading.Thread] = None
        # True once the CURRENT worker process has been asked to torch.compile (sticky until that
        # process exits). torch.compile leaves Inductor/Triton/CUDA allocator state that an
        # in-process uncompile cannot fully release, so the process is recycled instead.
        self._worker_used_compile: bool = False
        self._worker_compile_enabled: bool = False
        self._worker_restarts_after_compile: int = 0
        self._worker_compile_requested_pending: bool = False

    # ------------------------------------------------------------------
    # Engine Selection Persistence (default: "forge" until verified)
    # ------------------------------------------------------------------

    def _settings_path(self) -> Path:
        p = get_workspace_root() / "plinth" / "engine_settings.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def get_selected_engine(self) -> str:
        p = self._settings_path()
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                eng = str(data.get("engine") or "native").strip().lower()
                if eng in ("forge", "native"):
                    return eng
            except Exception:
                pass
        return "native"

    def set_selected_engine(self, engine: str) -> str:
        eng = str(engine or "").strip().lower()
        if eng not in ("forge", "native"):
            raise ValueError(f"Unsupported engine '{engine}'. Must be 'forge' or 'native'.")
        p = self._settings_path()
        tmp = p.with_suffix(".json.part")
        tmp.write_text(json.dumps({"engine": eng}, indent=2), encoding="utf-8")
        tmp.replace(p)
        return eng

    # ------------------------------------------------------------------
    # Subprocess Lifecycle
    # ------------------------------------------------------------------

    def _build_worker_cmd(self) -> tuple[list[str], dict[str, str]]:
        env = os.environ.copy()
        repo_root = str(Path(__file__).resolve().parents[2])
        extras_dir = str(get_paths()["native_extras"])
        py_parts = [p for p in [extras_dir, repo_root, env.get("PYTHONPATH", "")] if p]
        env["PYTHONPATH"] = os.pathsep.join(py_parts)
        env["PYTHONUNBUFFERED"] = "1"
        alloc_conf = env.get("PYTORCH_CUDA_ALLOC_CONF", "").strip()
        if not alloc_conf:
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        elif "expandable_segments" not in alloc_conf:
            env["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf.rstrip(",") + ",expandable_segments:True"

        if self._worker_cmd_override:
            cmd = [*self._worker_cmd_override, "--cancel-flag", self._cancel_flag_path]
            return cmd, env

        env_cmd = os.environ.get("PLINTH_NATIVE_WORKER_CMD", "").strip()
        if env_cmd:
            cmd = [*shlex.split(env_cmd), "--cancel-flag", self._cancel_flag_path]
            return cmd, env

        py = find_native_python()
        worker_script = str(Path(__file__).resolve().parent / "native_worker.py")
        return [py, "-u", worker_script, "--cancel-flag", self._cancel_flag_path], env

    def _start_stderr_drain(self, proc: subprocess.Popen[str]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        self._stderr_tail.clear()

        def _drain() -> None:
            try:
                for raw_line in stream:
                    line = raw_line.rstrip("\r\n")
                    if line:
                        self._stderr_tail.append(line)
                        try:
                            print(line if line.startswith("[native_worker]") else f"[native_worker] {line}", file=sys.stderr, flush=True)
                        except Exception:
                            pass
            except Exception:
                pass

        t = threading.Thread(target=_drain, name="plinth-native-worker-stderr", daemon=True)
        t.start()
        self._stderr_thread = t

    def _get_stderr_tail_text(self, max_chars: int = 1000) -> str:
        t = self._stderr_thread
        if t is not None and t.is_alive():
            try:
                t.join(timeout=0.25)
            except Exception:
                pass
        if not self._stderr_tail:
            return ""
        text = "\n".join(list(self._stderr_tail))
        return text[-max_chars:] if len(text) > max_chars else text

    def _ensure_worker_started_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        cmd, env = self._build_worker_cmd()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        self._start_stderr_drain(self._proc)
        self._worker_used_compile = False
        self._worker_compile_enabled = False
        # Wait for initial {"type": "ready"} handshake
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            err = self._get_stderr_tail_text(1000)
            self._proc = None
            self._state = "stopped"
            raise RuntimeError(f"Native worker failed to start: {err or 'no output'}")
        try:
            msg = json.loads(ready_line)
            if msg.get("vram"):
                self._vram = msg["vram"]
        except ValueError:
            pass
        self._state = "idle"
        return self._proc

    def _recycle_worker_after_compile_locked(self, reason: str) -> None:
        """Terminate the compiled worker process so the OS frees 100% of its CUDA/Inductor memory.

        Caller must hold self._io_lock so no command is in flight. Does NOT set the cancel flag
        (unlike interrupt), so the next command runs normally in a fresh worker process.
        """
        proc = self._proc
        if proc is None:
            self._worker_used_compile = False
            self._worker_compile_enabled = False
            return
        print(f"[native_engine] Recycling native worker after torch.compile ({reason}).", file=sys.stderr, flush=True)
        self._terminate_worker_locked_refs(proc)
        self._worker_restarts_after_compile += 1

    def _prepare_worker_for_command_locked(self, cmd: str, payload: dict[str, Any]) -> None:
        """Recycle a worker that has used torch.compile when compile is being turned off."""
        proc = self._proc
        alive = proc is not None and proc.poll() is None
        if not alive:
            if proc is not None:
                # Dead process object left behind: drop it and forget its compile history.
                self._proc = None
            self._worker_used_compile = False
            self._worker_compile_enabled = False
            return
        if cmd not in ("txt2img", "hires_fix"):
            return
        want = bool(payload.get("torch_compile", False))
        if self._worker_used_compile and not want:
            self._recycle_worker_after_compile_locked("torch_compile turned off")

    def _send_command(
        self,
        cmd: str,
        payload: Optional[dict[str, Any]] = None,
        *,
        progress_cb: Optional[Any] = None,
    ) -> dict[str, Any]:
        req_id = uuid.uuid4().hex[:10]
        req = {"id": req_id, "cmd": cmd, **(payload or {})}

        with self._io_lock:
            if cmd in ("txt2img", "hires_fix", "upscale"):
                self._clear_cancel_flag()
            self._prepare_worker_for_command_locked(cmd, payload or {})
            if cmd in ("txt2img", "hires_fix") and bool((payload or {}).get("torch_compile", False)):
                # Mark before sending: compile may happen even if the generation later fails.
                self._worker_used_compile = True
            with self._lock:
                proc = self._ensure_worker_started_locked()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()

            while True:
                line = proc.stdout.readline()
                if not line:
                    stderr_tail = self._get_stderr_tail_text(1000)
                    with self._lock:
                        self._proc = None
                        self._state = "stopped"
                        self._loaded_checkpoint = None
                        self._progress["active"] = False
                        self._worker_used_compile = False
                        self._worker_compile_enabled = False
                        self._worker_compile_requested_pending = False
                    raise RuntimeError(f"Native worker exited unexpectedly. {stderr_tail}".strip())

                try:
                    msg = json.loads(line)
                except ValueError:
                    continue

                mtype = msg.get("type")
                if mtype == "progress":
                    with self._lock:
                        self._progress.update(
                            {
                                "active": True,
                                "phase": msg.get("phase", self._progress.get("phase", "base")),
                                "current_step": int(msg.get("current_step", 0)),
                                "total_steps": int(msg.get("total_steps", 0)),
                                "percent": float(msg.get("percent", 0.0)),
                                "message": msg.get("message", ""),
                            }
                        )
                        if msg.get("preview"):
                            self._progress["preview"] = msg["preview"]
                    if progress_cb is not None:
                        try:
                            progress_cb(msg)
                        except Exception:
                            pass
                    continue

                if mtype == "response" and msg.get("id") == req_id:
                    if cmd in ("txt2img", "hires_fix"):
                        want_compile = bool((payload or {}).get("torch_compile", False))
                        if want_compile or msg.get("compile_used_ever"):
                            self._worker_used_compile = True
                        self._worker_compile_enabled = want_compile
                        self._worker_compile_requested_pending = False
                    elif msg.get("compile_used_ever"):
                        self._worker_used_compile = True
                    if msg.get("vram"):
                        with self._lock:
                            self._vram = msg["vram"]
                    if not msg.get("ok"):
                        if self._worker_compile_requested_pending:
                            self._worker_used_compile = True
                            self._worker_compile_requested_pending = False
                        err_text = str(msg.get("error") or "Native worker error")
                        if msg.get("cancelled"):
                            raise InterruptedError(err_text)
                        raise RuntimeError(err_text)
                    return msg

    # ------------------------------------------------------------------
    # Model Path Resolution Helpers
    # ------------------------------------------------------------------

    def resolve_checkpoint_path(self, name_or_path: str) -> Path:
        raw = str(name_or_path or "").strip()
        if not raw:
            # Pick first available local checkpoint
            ckpts = self.list_local_checkpoints()
            if not ckpts:
                raise FileNotFoundError("No local checkpoints found in /workspace/models/checkpoints.")
            return Path(ckpts[0]["path"])
        p = Path(raw)
        if p.is_file():
            return p.resolve()
        # Strip Forge hash suffix like "RealTastic_Pro_V2.safetensors [abc123]"
        cleaned = raw.split(" [", 1)[0].strip()
        ckpt_dir = get_paths()["checkpoints"]
        for cand in (ckpt_dir / cleaned, ckpt_dir / Path(cleaned).name):
            if cand.is_file():
                return cand.resolve()
        for f in ckpt_dir.rglob("*"):
            if f.is_file() and f.suffix.lower() in (".safetensors", ".ckpt"):
                if f.name.lower() == cleaned.lower() or f.stem.lower() == Path(cleaned).stem.lower():
                    return f.resolve()
        raise FileNotFoundError(f"Checkpoint not found: {raw}")

    def resolve_module_path(self, name_or_path: str) -> Optional[Path]:
        raw = str(name_or_path or "").strip()
        if not raw or raw.lower() in ("automatic", "none"):
            return None
        p = Path(raw)
        if p.is_file():
            return p.resolve()
        paths = get_paths()
        for folder in (paths["vae"], paths["text_encoder"]):
            for f in folder.rglob("*"):
                if f.is_file() and f.suffix.lower() in (".safetensors", ".pt", ".ckpt"):
                    if f.name.lower() == raw.lower() or f.stem.lower() == Path(raw).stem.lower():
                        return f.resolve()
        return None

    @staticmethod
    def _lora_mtime_ns(f: Path) -> int:
        try:
            return f.stat().st_mtime_ns
        except OSError:
            return -1

    def _lora_candidates(self) -> list[tuple[Path, str]]:
        """All local LoRA files as (path, source), ordered newest-first by mtime.

        Trained project outputs come from <project>/output; /workspace/models/loras holds
        downloaded LoRAs and symlinks that mirror project epochs.
        """
        paths = get_paths()
        found: list[tuple[Path, str]] = []
        projects = paths["projects"]
        if projects.exists():
            for f in projects.rglob("*.safetensors"):
                if not f.is_file() or f.name.startswith("."):
                    continue
                if "output" not in f.relative_to(projects).parts:
                    continue
                found.append((f, "project"))
        loras_dir = paths["loras"]
        if loras_dir.exists():
            for f in loras_dir.rglob("*.safetensors"):
                if not f.is_file() or f.name.startswith("."):
                    continue
                source = "loras"
                if f.is_symlink():
                    # Mirrors created by sync_epochs_to_forge() point into <project>/output.
                    try:
                        f.resolve().relative_to(projects.resolve())
                        source = "project"
                    except (OSError, ValueError):
                        pass
                found.append((f, source))
        # Newest first; deterministic tie-break by path.
        found.sort(key=lambda item: (-self._lora_mtime_ns(item[0]), str(item[0])))
        return found

    def resolve_lora_path(self, name_or_path: str) -> Optional[Path]:
        raw = str(name_or_path or "").strip()
        if not raw:
            return None
        p = Path(raw)
        if p.is_file():
            return p.resolve()
        raw_name = Path(raw).name.lower()
        raw_stem = Path(raw).stem.lower()

        # Duplicate names (same LoRA filename in several folders, e.g. a re-trained project
        # and an older copy in models/loras) resolve to the newest file by mtime.
        for f, _source in self._lora_candidates():
            if f.name.lower() == raw_name or f.stem.lower() == raw_stem:
                return f.resolve()
        return None

    def list_local_loras(self) -> list[dict[str, Any]]:
        paths = get_paths()
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        # Newest-first, so when several files share a LoRA name the newest one is listed.
        for f, source in self._lora_candidates():
            key = f.stem.lower()
            if key in seen:
                continue
            seen.add(key)
            entry: dict[str, Any] = {
                "name": f.stem,
                "alias": f.stem,
                "filename": f.name,
                "path": str(f.resolve()),
                "source": source,
            }
            if source == "project":
                try:
                    rel = f.resolve().relative_to(paths["projects"].resolve())
                    if rel.parts:
                        entry["project_name"] = rel.parts[0]
                except Exception:
                    pass
            out.append(entry)

        # Attach saved sidecar trigger_words, recommended_weight, and base_model
        try:
            from app.services.model_manager import model_manager
            sidecar_index = model_manager.get_lora_sidecar_index()
            for item in out:
                sc = sidecar_index.get(str(item["name"]).lower()) or sidecar_index.get(str(item["filename"]).lower())
                if sc:
                    if sc.get("trigger_words"):
                        item["trigger_words"] = sc["trigger_words"]
                    if sc.get("recommended_weight") is not None:
                        item["recommended_weight"] = sc["recommended_weight"]
                    if sc.get("base_model"):
                        item["base_model"] = sc["base_model"]
        except Exception:
            pass
        return out

    def list_local_checkpoints(self) -> list[dict[str, Any]]:
        ckpt_dir = get_paths()["checkpoints"]
        out: list[dict[str, Any]] = []
        if ckpt_dir.exists():
            for f in sorted(ckpt_dir.rglob("*")):
                if f.is_file() and f.suffix.lower() in (".safetensors", ".ckpt") and not f.name.startswith("."):
                    if ".kohya_cache" in f.parts:
                        continue
                    try:
                        from app.services.safetensors_io import detect_model_family

                        det = detect_model_family(path=f)
                        fam = det.get("family", "sdxl")
                        arch = det.get("architecture", "sdxl")
                    except Exception:
                        fam = "sdxl"
                        arch = "sdxl"
                    out.append({
                        "title": f.name,
                        "model_name": f.stem,
                        "filename": f.name,
                        "path": str(f.resolve()),
                        "model_family": fam,
                        "architecture": arch,
                    })
        return out

    def list_local_upscalers(self) -> list[str]:
        root = get_workspace_root()
        names = ["None", "Latent", "Latent (bicubic)", "Lanczos"]
        for d in (root / "models" / "ESRGAN", root / "models" / "upscalers"):
            if d.is_dir():
                for f in sorted(d.iterdir()):
                    if f.is_file() and f.suffix.lower() in (".pth", ".pt", ".safetensors", ".ckpt"):
                        if f.stem not in names:
                            names.append(f.stem)
        return names

    def _upscaler_dirs(self) -> list[str]:
        root = get_workspace_root()
        return [str(root / "models" / "ESRGAN"), str(root / "models" / "upscalers")]

    def _embeddings_dirs(self) -> list[str]:
        root = get_workspace_root()
        return [str(root / "models" / "embeddings")]

    # ------------------------------------------------------------------
    # Public Engine Operations
    # ------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            if not running:
                self._state = "stopped"
                self._loaded_checkpoint = None
                self._loaded_vae = None
                self._loaded_modules = []
            return {
                "running": running,
                "state": self._state,
                "loaded_checkpoint": self._loaded_checkpoint,
                "loaded_checkpoint_name": Path(self._loaded_checkpoint).name if self._loaded_checkpoint else None,
                "loaded_vae": self._loaded_vae,
                "loaded_modules": list(self._loaded_modules),
                "arch": self._arch,
                "vram": dict(self._vram),
                "last_error": self._last_error,
                "gpu": gpu_coordinator.get_status(),
            }

    def get_progress(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._progress)

    def _clear_cancel_flag(self) -> None:
        try:
            if os.path.exists(self._cancel_flag_path):
                os.remove(self._cancel_flag_path)
        except OSError:
            pass

    def interrupt(self) -> dict[str, Any]:
        try:
            Path(self._cancel_flag_path).write_text("cancel", encoding="utf-8")
        except OSError:
            pass
        return {"ok": True, "cancelled": True}

    @staticmethod
    def _sweep_orphan_native_workers(exclude_pids: set[int]) -> list[int]:
        """Find and SIGKILL any orphaned native_worker.py subprocesses still holding GPU VRAM."""
        import signal as _sig

        killed: list[int] = []
        my_pid = os.getpid()
        proc_root = Path("/proc")
        if not proc_root.is_dir():
            return killed
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == my_pid or pid in exclude_pids:
                continue
            try:
                cmdline = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore")
            except OSError:
                continue
            if "native_worker.py" not in cmdline or "native_train_worker.py" in cmdline:
                continue
            try:
                os.kill(pid, _sig.SIGKILL)
                killed.append(pid)
            except OSError:
                pass
        return killed

    @staticmethod
    def _query_gpu_vram_used_mb() -> Optional[int]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                text=True,
            ).strip()
            first = out.splitlines()[0].strip() if out else ""
            return int(float(first)) if first else None
        except Exception:
            return None

    def _terminate_worker_locked_refs(self, proc: subprocess.Popen[str]) -> list[int]:
        """Hard-kill one worker process group and close its pipes. Caller detached it from self._proc."""
        import signal as _sig

        killed: list[int] = []
        if proc.poll() is None:
            # Terminate process group first (1.5s grace), then hard SIGKILL so stuck CUDA ops release VRAM immediately
            try:
                pgid = os.getpgid(proc.pid)
            except OSError:
                pgid = None
            try:
                if pgid is not None:
                    os.killpg(pgid, _sig.SIGTERM)
                else:
                    proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    if pgid is not None:
                        os.killpg(pgid, _sig.SIGKILL)
                except OSError:
                    pass
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
            if proc.poll() is None:
                # Last resort: make sure a worker that ignored the grace period is gone before we continue.
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
        killed.append(proc.pid)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass
        with self._lock:
            if self._proc is proc:
                self._proc = None
            self._worker_used_compile = False
            self._worker_compile_enabled = False
            self._worker_compile_requested_pending = False
        return killed

    def unload_and_stop(self) -> dict[str, Any]:
        """Hard-terminate the native_worker subprocess (and any orphans) so Linux/CUDA frees 100% of VRAM.

        Always kills the process (never an in-process unload), so a worker that used torch.compile
        can never leave compiled CUDA/Inductor memory behind after Clear VRAM.
        """
        # Never take _io_lock here: a hung generation holds it while blocked on the worker, and
        # Clear VRAM must still be able to kill that worker.
        self.interrupt()
        proc: Optional[subprocess.Popen[str]] = None
        with self._lock:
            proc = self._proc
            self._proc = None

        killed_pids: list[int] = []
        handled_pids: set[int] = set()
        if proc is not None:
            handled_pids.add(proc.pid)
            killed_pids.extend(self._terminate_worker_locked_refs(proc))

        # Sweep any orphaned native_worker.py processes that might still pin VRAM
        killed_pids.extend(self._sweep_orphan_native_workers(handled_pids))

        try:
            if os.path.exists(self._cancel_flag_path):
                os.remove(self._cancel_flag_path)
        except OSError:
            pass

        with self._lock:
            self._proc = None
            self._state = "stopped"
            self._loaded_checkpoint = None
            self._loaded_vae = None
            self._loaded_modules = []
            self._worker_used_compile = False
            self._worker_compile_enabled = False
            self._worker_compile_requested_pending = False
            self._vram = {
                "cuda": self._vram.get("cuda", False),
                "allocated_mb": 0,
                "reserved_mb": 0,
                "total_mb": self._vram.get("total_mb", 0),
            }
            self._progress = {
                "active": False,
                "phase": "idle",
                "current_step": 0,
                "total_steps": 0,
                "percent": 0.0,
                "preview": None,
                "message": "",
            }
        gpu_coordinator.release_native()
        vram_used_mb = self._query_gpu_vram_used_mb()
        return {
            "ok": True,
            "state": "stopped",
            "vram_allocated_mb": 0,
            "gpu_vram_used_mb": vram_used_mb,
            "killed_pids": killed_pids,
        }

    def load_model(
        self,
        checkpoint: str,
        vae: Optional[str] = None,
        modules: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        ckpt_path = self.resolve_checkpoint_path(checkpoint)
        gpu_coordinator.acquire_native(detail=ckpt_path.name)

        vae_path = self.resolve_module_path(vae or "")
        mod_paths = [str(p) for m in (modules or []) if (p := self.resolve_module_path(m)) is not None]

        with self._lock:
            self._state = "loading"
            self._last_error = None
        try:
            resp = self._send_command(
                "load",
                {
                    "checkpoint_path": str(ckpt_path),
                    "vae_path": str(vae_path) if vae_path else None,
                    "module_paths": mod_paths,
                },
            )
            with self._lock:
                self._loaded_checkpoint = str(ckpt_path)
                self._loaded_vae = str(vae_path) if vae_path else None
                self._loaded_modules = mod_paths
                self._arch = str(resp.get("arch") or "sdxl")
                self._state = "idle"
            return self.get_status()
        except Exception as exc:
            with self._lock:
                self._state = "idle" if (self._proc and self._proc.poll() is None) else "stopped"
                self._last_error = str(exc)
            raise

    def txt2img(self, payload: dict[str, Any]) -> dict[str, Any]:
        ov = payload.get("override_settings") or {}
        ckpt_name = (
            payload.get("checkpoint")
            or ov.get("sd_model_checkpoint")
            or self._loaded_checkpoint
            or ""
        )
        ckpt_path = self.resolve_checkpoint_path(ckpt_name)
        gpu_coordinator.acquire_native(detail=ckpt_path.name)

        vae_name = payload.get("vae") or ov.get("sd_vae") or ""
        vae_path = self.resolve_module_path(vae_name)
        raw_mods = list(payload.get("modules") or ov.get("forge_additional_modules") or [])
        mod_paths = [str(p) for m in raw_mods if (p := self.resolve_module_path(m)) is not None]

        clean_prompt, merged_loras = extract_loras_and_clean_prompt(
            payload.get("prompt", ""),
            extra_loras=payload.get("loras") or [],
        )
        resolved_loras: list[dict[str, Any]] = []
        for l in merged_loras:
            lp = self.resolve_lora_path(l.get("path") or l["name"])
            resolved_loras.append({**l, "path": str(lp) if lp else ""})

        with self._lock:
            self._state = "busy"
            self._last_error = None
            self._progress = {
                "active": True,
                "phase": "starting",
                "current_step": 0,
                "total_steps": int(payload.get("steps", 28)),
                "percent": 0.0,
                "preview": None,
                "message": f"Starting {ckpt_path.name}…",
            }

        try:
            req = {
                "checkpoint_path": str(ckpt_path),
                "vae_path": str(vae_path) if vae_path else None,
                "module_paths": mod_paths,
                "prompt": clean_prompt,
                "negative_prompt": payload.get("negative_prompt", ""),
                "loras": merged_loras,
                "resolved_loras": resolved_loras,
                "sampler_name": payload.get("sampler_name") or "Euler a",
                "scheduler": payload.get("scheduler") or "Automatic",
                "width": int(payload.get("width", 832)),
                "height": int(payload.get("height", 1152)),
                "steps": int(payload.get("steps", 28)),
                "cfg_scale": float(payload.get("cfg_scale", 6.5)),
                "clip_skip": payload.get("clip_skip") if payload.get("clip_skip") not in (None, "") else (ov.get("CLIP_stop_at_last_layers") or "auto"),
                "seed": int(payload["seed"]) if payload.get("seed") is not None else -1,
                "n_iter": int(payload.get("n_iter", 1)),
                "enable_hr": bool(payload.get("enable_hr", False)),
                "hr_scale": float(payload.get("hr_scale", 1.5)),
                "hr_upscaler": payload.get("hr_upscaler") or "Latent",
                "hr_second_pass_steps": int(payload.get("hr_second_pass_steps", 0)),
                "denoising_strength": float(payload.get("denoising_strength", 0.35)),
                "hr_cfg": float(payload.get("hr_cfg") or 0),
                "enable_face_detailer": bool(payload.get("enable_face_detailer", False)),
                "face_denoise": float(payload.get("face_denoise", 0.4)),
                "face_steps": int(payload.get("face_steps", 16)),
                "face_padding": int(payload.get("face_padding", 48)),
                "face_max_faces": int(payload.get("face_max_faces", 3)),
                "torch_compile": bool(payload.get("torch_compile", False)),
                "upscaler_dirs": self._upscaler_dirs(),
                "embeddings_dirs": self._embeddings_dirs(),
                "improve_while_generating": bool(payload.get("improve_while_generating", False)),
                "steering_strength": max(0.0, min(0.12, float(payload.get("steering_strength", 0.06)))),
                "preferences_dir": str(get_paths()["preferences"]),
            }
            resp = self._send_command("txt2img", req)
            result = resp.get("result") or {}
            with self._lock:
                self._loaded_checkpoint = str(ckpt_path)
                self._loaded_vae = str(vae_path) if vae_path else None
                self._loaded_modules = mod_paths
                self._arch = str(result.get("arch") or self._arch)
                self._state = "idle"
                self._progress["active"] = False
                self._progress["percent"] = 100.0
            return {
                **result,
                "checkpoint_path": str(ckpt_path),
                "vae_path": str(vae_path) if vae_path else None,
                "module_paths": mod_paths,
                "resolved_loras": resolved_loras,
            }
        except InterruptedError:
            self._clear_cancel_flag()
            with self._lock:
                self._state = "idle" if (self._proc and self._proc.poll() is None) else "stopped"
                self._progress["active"] = False
                self._progress["phase"] = "idle"
                self._progress["message"] = "Cancelled."
            raise
        except Exception as exc:
            self._clear_cancel_flag()
            with self._lock:
                self._state = "idle" if (self._proc and self._proc.poll() is None) else "stopped"
                self._progress["active"] = False
                self._progress["phase"] = "idle"
                self._last_error = str(exc)
            raise

    def hires_fix(self, payload: dict[str, Any]) -> dict[str, Any]:
        ov = payload.get("override_settings") or {}
        ckpt_name = (
            payload.get("checkpoint")
            or ov.get("sd_model_checkpoint")
            or self._loaded_checkpoint
            or ""
        )
        ckpt_path = self.resolve_checkpoint_path(ckpt_name)
        gpu_coordinator.acquire_native(detail=ckpt_path.name)

        vae_name = payload.get("vae") or ov.get("sd_vae") or ""
        vae_path = self.resolve_module_path(vae_name)
        raw_mods = list(payload.get("modules") or ov.get("forge_additional_modules") or [])
        mod_paths = [str(p) for m in raw_mods if (p := self.resolve_module_path(m)) is not None]

        clean_prompt, merged_loras = extract_loras_and_clean_prompt(
            payload.get("prompt", ""),
            extra_loras=payload.get("loras") or [],
        )
        resolved_loras: list[dict[str, Any]] = []
        for l in merged_loras:
            lp = self.resolve_lora_path(l.get("path") or l["name"])
            resolved_loras.append({**l, "path": str(lp) if lp else ""})

        with self._lock:
            self._state = "busy"
            self._last_error = None
            self._progress = {
                "active": True,
                "phase": "hires",
                "current_step": 0,
                "total_steps": int(payload.get("hr_second_pass_steps") or payload.get("steps") or 12),
                "percent": 0.0,
                "preview": None,
                "message": "Applying Hires Fix…",
            }

        try:
            req = {
                "checkpoint_path": str(ckpt_path),
                "vae_path": str(vae_path) if vae_path else None,
                "module_paths": mod_paths,
                "image_b64": payload["image_b64"],
                "prompt": clean_prompt,
                "negative_prompt": payload.get("negative_prompt", ""),
                "loras": merged_loras,
                "resolved_loras": resolved_loras,
                "sampler_name": payload.get("sampler_name") or "Euler a",
                "scheduler": payload.get("scheduler") or "Automatic",
                "steps": int(payload.get("steps", 28)),
                "cfg_scale": float(payload.get("cfg_scale", 6.5)),
                "clip_skip": payload.get("clip_skip") if payload.get("clip_skip") not in (None, "") else (ov.get("CLIP_stop_at_last_layers") or "auto"),
                "seed": int(payload["seed"]) if payload.get("seed") is not None else -1,
                "hr_scale": float(payload.get("hr_scale", 1.5)),
                "hr_upscaler": payload.get("hr_upscaler") or "Latent",
                "hr_second_pass_steps": int(payload.get("hr_second_pass_steps", 0)),
                "denoising_strength": float(payload.get("denoising_strength", 0.35)),
                "hr_cfg": float(payload.get("hr_cfg") or 0),
                "torch_compile": bool(payload.get("torch_compile", False)),
                "upscaler_dirs": self._upscaler_dirs(),
                "embeddings_dirs": self._embeddings_dirs(),
            }
            resp = self._send_command("hires_fix", req)
            result = resp.get("result") or {}
            with self._lock:
                self._loaded_checkpoint = str(ckpt_path)
                self._loaded_vae = str(vae_path) if vae_path else None
                self._loaded_modules = mod_paths
                self._state = "idle"
                self._progress["active"] = False
                self._progress["percent"] = 100.0
            return {
                **result,
                "checkpoint_path": str(ckpt_path),
                "vae_path": str(vae_path) if vae_path else None,
                "module_paths": mod_paths,
                "resolved_loras": resolved_loras,
            }
        except InterruptedError:
            self._clear_cancel_flag()
            with self._lock:
                self._state = "idle" if (self._proc and self._proc.poll() is None) else "stopped"
                self._progress["active"] = False
                self._progress["phase"] = "idle"
                self._progress["message"] = "Cancelled."
            raise
        except Exception as exc:
            self._clear_cancel_flag()
            with self._lock:
                self._state = "idle" if (self._proc and self._proc.poll() is None) else "stopped"
                self._progress["active"] = False
                self._progress["phase"] = "idle"
                self._last_error = str(exc)
            raise


    def upscale(
        self,
        payload: dict[str, Any],
        *,
        progress_cb: Optional[Any] = None,
    ) -> dict[str, Any]:
        gpu_coordinator.acquire_native(detail=str(payload.get("upscaler_model") or "upscale"))
        detail_strength = max(0.0, min(0.6, float(payload.get("detail_strength") or 0.0)))
        detail_ckpt_raw = str(payload.get("detail_checkpoint") or "auto").strip()
        detail_ckpt_path = ""
        with self._lock:
            loaded_ckpt = self._loaded_checkpoint
            loaded_vae = self._loaded_vae
        if detail_strength > 0.0:
            if detail_ckpt_raw.lower() in ("", "auto"):
                if loaded_ckpt and Path(loaded_ckpt).is_file():
                    detail_ckpt_path = loaded_ckpt
                else:
                    raise ValueError(
                        "No checkpoint is currently loaded in Generate. "
                        "Load a checkpoint in Generate or choose a Detail checkpoint under Advanced."
                    )
            else:
                detail_ckpt_path = str(self.resolve_checkpoint_path(detail_ckpt_raw))

        with self._lock:
            self._state = "generating"
            self._last_error = None
            self._progress = {
                "active": True,
                "phase": "preparing",
                "current_step": 0,
                "total_steps": 1,
                "percent": 2.0,
                "message": "Preparing…",
                "preview": None,
            }

        try:
            req = {
                "image_path": payload.get("image_path"),
                "image_b64": payload.get("image_b64"),
                "output_path": payload.get("output_path"),
                "upscaler_model": payload.get("upscaler_model") or "Lanczos",
                "scale": float(payload.get("scale", 2.0)),
                "detail_strength": detail_strength,
                "detail_checkpoint_path": detail_ckpt_path,
                "vae_path": payload.get("vae_path") or loaded_vae,
                "tile_size": int(payload.get("tile_size") or 512),
                "tile_overlap": int(payload.get("tile_overlap") or 64),
                "output_format": payload.get("output_format") or "png",
                "jpg_quality": int(payload.get("jpg_quality") or 95),
                "upscaler_dirs": self._upscaler_dirs(),
                "embeddings_dirs": self._embeddings_dirs(),
            }
            resp = self._send_command("upscale", req, progress_cb=progress_cb)
            result = resp.get("result") or {}
            with self._lock:
                if detail_ckpt_path:
                    self._loaded_checkpoint = detail_ckpt_path
                self._state = "idle"
                self._progress["active"] = False
                self._progress["percent"] = 100.0
            return result
        except InterruptedError:
            self._clear_cancel_flag()
            with self._lock:
                self._state = "idle" if (self._proc and self._proc.poll() is None) else "stopped"
                self._progress["active"] = False
                self._progress["phase"] = "idle"
                self._progress["message"] = "Cancelled."
            raise
        except Exception as exc:
            self._clear_cancel_flag()
            with self._lock:
                self._state = "idle" if (self._proc and self._proc.poll() is None) else "stopped"
                self._progress["active"] = False
                self._progress["phase"] = "idle"
                self._last_error = str(exc)
            raise


native_engine = NativeEngineManager()
gpu_coordinator.register_native_unloader(native_engine.unload_and_stop)
