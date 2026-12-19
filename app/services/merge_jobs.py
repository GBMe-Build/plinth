"""Subprocess job manager, model inventory, presets, and path safety for Plinth Merge & LoRA Tools."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from app.config import get_paths
from app.services.safetensors_io import detect_module_role, inspect_safetensors

WORKER_SCRIPT = Path(__file__).resolve().parent / "merge_worker.py"
PRESET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$")
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _python_has_numpy(py_path: str) -> bool:
    try:
        res = subprocess.run(
            [py_path, "-c", "import numpy"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


_CACHED_MERGE_PYTHON: Optional[str] = None


def find_merge_python() -> str:
    """Locate the Python interpreter for merge_worker.py (Kohya Python on RunPod, numpy Python locally)."""
    global _CACHED_MERGE_PYTHON
    env_py = os.environ.get("PLINTH_MERGE_PYTHON", "").strip()
    if env_py and Path(env_py).is_file():
        return env_py
    if _CACHED_MERGE_PYTHON and Path(_CACHED_MERGE_PYTHON).is_file():
        return _CACHED_MERGE_PYTHON

    candidates: list[str] = [
        "/venv/bin/python",
        "/venvs/kohya_ss/bin/python",
        sys.executable,
        "/usr/bin/python3",
    ]
    which_py = shutil.which("python3")
    if which_py and which_py not in candidates:
        candidates.append(which_py)

    for cand in candidates:
        if cand and Path(cand).is_file() and _python_has_numpy(cand):
            _CACHED_MERGE_PYTHON = cand
            return cand

    raise RuntimeError(
        "No Python interpreter with numpy/torch found for merge worker. "
        "Set PLINTH_MERGE_PYTHON or ensure Kohya's venv is installed."
    )


def allowed_model_roots() -> list[Path]:
    p = get_paths()
    return [
        p["checkpoints"].resolve(),
        p["loras"].resolve(),
        p["vae"].resolve(),
        p["text_encoder"].resolve(),
        p["projects"].resolve(),
    ]


def resolve_allowed_model_path(raw_path: str) -> Path:
    """Validate and resolve a user-supplied model path inside allowed workspace model roots."""
    if not raw_path or not str(raw_path).strip():
        raise ValueError("Model path is required.")
    p = Path(raw_path)
    if not p.is_absolute():
        # Allow relative filename lookup across model directories
        paths = get_paths()
        for folder in (paths["checkpoints"], paths["loras"], paths["vae"], paths["text_encoder"]):
            cand = folder / raw_path
            if cand.exists():
                p = cand
                break
    resolved = p.resolve()
    roots = allowed_model_roots()
    if not any(resolved == root or root in resolved.parents for root in roots):
        raise ValueError(f"Path is outside allowed model directories: {raw_path}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Model file not found: {raw_path}")
    if resolved.suffix.lower() != ".safetensors":
        raise ValueError(f"Only .safetensors files are supported (got {resolved.name}).")
    return resolved


def sanitize_output_filename(name: str, default_stem: str) -> str:
    raw = (name or "").strip()
    if not raw:
        raw = default_stem
    # Strip any directory traversal
    raw = Path(raw).name
    if raw.lower().endswith(".safetensors"):
        raw = raw[:-len(".safetensors")]
    clean = SAFE_FILENAME_RE.sub("_", raw).strip("._-")
    if not clean:
        clean = default_stem
    return f"{clean}.safetensors"


def resolve_output_path(folder_key: str, filename: str, default_stem: str, input_paths: list[Path]) -> Path:
    """Resolve a safe output path inside checkpoints or loras, preventing input overwrite."""
    paths = get_paths()
    if folder_key not in ("checkpoints", "loras"):
        raise ValueError(f"Invalid output folder: {folder_key}")
    target_dir = paths[folder_key].resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_output_filename(filename, default_stem)
    out = (target_dir / safe_name).resolve()
    if target_dir not in out.parents:
        raise ValueError("Invalid output filename.")
    input_resolved = {p.resolve() for p in input_paths if p}
    if out in input_resolved:
        raise ValueError(f"Output filename '{safe_name}' would overwrite an input model. Choose a different name.")
    return out


def list_merge_models() -> dict[str, Any]:
    """Return local checkpoints, LoRAs (deduplicated), VAEs, and Text Encoders with fast header metadata."""
    paths = get_paths()

    def _scan_dir(folder: Path, kind: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        seen_real: set[str] = set()
        if not folder.exists():
            return items
        for f in sorted(folder.rglob("*.safetensors")):
            # Ignore hidden cache / .part files
            if any(part.startswith(".") for part in f.relative_to(folder).parts):
                continue
            try:
                real = str(f.resolve())
            except OSError:
                continue
            if real in seen_real:
                continue
            seen_real.add(real)
            try:
                st = f.stat()
            except OSError:
                continue
            rel = str(f.relative_to(folder))
            entry: dict[str, Any] = {
                "name": rel,
                "filename": f.name,
                "path": str(f),
                "size_bytes": st.st_size,
                "kind": kind,
            }
            try:
                if kind in ("vae", "text_encoder"):
                    role_info = detect_module_role(f)
                    entry["role"] = role_info["role"]
                    entry["role_label"] = role_info["label"]
                    entry["hidden_size"] = role_info.get("hidden_size")
                else:
                    insp = inspect_safetensors(f)
                    entry["architecture"] = insp["architecture"]
                    entry["sub_architecture"] = insp.get("sub_architecture")
                    entry["dominant_dtype"] = insp["dominant_dtype"]
                    entry["supports_block_sliders"] = insp["supports_block_sliders"]
                    entry["lora_format"] = insp.get("lora_format")
            except Exception:
                entry["architecture"] = "unknown"
                entry["supports_block_sliders"] = kind == "checkpoint"
            items.append(entry)
        return items

    checkpoints = _scan_dir(paths["checkpoints"], "checkpoint")
    loras = _scan_dir(paths["loras"], "lora")
    vaes = _scan_dir(paths["vae"], "vae")
    text_encoders = _scan_dir(paths["text_encoder"], "text_encoder")

    return {
        "checkpoints": checkpoints,
        "loras": loras,
        "vaes": vaes,
        "text_encoders": text_encoders,
    }


def list_all_override_modules() -> list[dict[str, Any]]:
    """Return combined VAE + Text Encoder modules with detected roles for Generate & Save Active Model."""
    inv = list_merge_models()
    modules: list[dict[str, Any]] = []
    for item in inv["vaes"]:
        modules.append({
            **item,
            "source_dir": "vae",
            "role": item.get("role") or "vae",
            "role_label": item.get("role_label") or "VAE",
        })
    for item in inv["text_encoders"]:
        modules.append({
            **item,
            "source_dir": "text_encoder",
            "role": item.get("role") or "unknown",
            "role_label": item.get("role_label") or "Text Encoder",
        })
    return modules


# ---------------------------------------------------------------------------
# JSON Presets (saved under /workspace/plinth/presets)
# ---------------------------------------------------------------------------

def list_presets() -> list[dict[str, Any]]:
    preset_dir = get_paths()["presets"]
    out: list[dict[str, Any]] = []
    for f in sorted(preset_dir.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("name", f.stem)
                out.append(data)
        except Exception:
            continue
    return out


def save_preset(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    clean_name = (name or "").strip()
    if not PRESET_NAME_RE.match(clean_name):
        raise ValueError("Preset name must be 1–64 characters (letters, numbers, spaces, _, -, .).")
    preset_dir = get_paths()["presets"]
    preset_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "name": clean_name,
        "updated_at": _utc_now_iso(),
        "method": payload.get("method", "weighted_sum"),
        "alpha": float(payload.get("alpha", 0.5)),
        "slider_mode": payload.get("slider_mode", "easy"),
        "easy_weights": payload.get("easy_weights") or {},
        "block_weights": payload.get("block_weights") or {},
        "text_encoder_weight": payload.get("text_encoder_weight"),
        "density": payload.get("density", 0.5),
        "epsilon": payload.get("epsilon", 0.1),
        "gamma": payload.get("gamma", 0.01),
        "nuslerp_rowwise": bool(payload.get("nuslerp_rowwise", False)),
        "norm_clamp": bool(payload.get("norm_clamp", False)),
    }
    target = preset_dir / f"{clean_name}.json"
    target.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def delete_preset(name: str) -> bool:
    clean_name = (name or "").strip()
    if not PRESET_NAME_RE.match(clean_name):
        raise ValueError("Invalid preset name.")
    target = get_paths()["presets"] / f"{clean_name}.json"
    if target.is_file():
        target.unlink()
        return True
    return False


# ---------------------------------------------------------------------------
# Synchronous Dry-Run Helper & Background Subprocess Job Manager
# ---------------------------------------------------------------------------

def run_worker_sync(cfg: dict[str, Any], timeout: int = 60) -> dict[str, Any]:
    """Run merge_worker.py synchronously (used for fast dry_run preflight calls)."""
    py = find_merge_python()
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(cfg, tf)
        cfg_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [py, str(WORKER_SCRIPT), str(cfg_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        last_result: Optional[dict[str, Any]] = None
        last_error: Optional[str] = None
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("event") == "done":
                last_result = ev.get("result")
            elif ev.get("event") == "error":
                last_error = str(ev.get("error") or "Worker error")
        if last_error:
            raise ValueError(last_error)
        if last_result is not None:
            return last_result
        stderr = (proc.stderr or "").strip()
        raise RuntimeError(stderr or f"Merge worker exited with code {proc.returncode}")
    finally:
        try:
            cfg_path.unlink(missing_ok=True)
        except OSError:
            pass


class MergeJobManager:
    """Thread-safe subprocess job manager with a single heavy-job lock and atomic .part cleanup."""

    def __init__(self, on_complete: Optional[Callable[[dict[str, Any]], None]] = None) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._active_job_id: Optional[str] = None
        self._on_complete = on_complete

    def set_on_complete(self, cb: Optional[Callable[[dict[str, Any]], None]]) -> None:
        self._on_complete = cb

    def get_active_job(self) -> Optional[dict[str, Any]]:
        with self._lock:
            if self._active_job_id and self._active_job_id in self._jobs:
                job = self._jobs[self._active_job_id]
                if job["status"] in ("queued", "running"):
                    return dict(job)
            return None

    def get(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list(self, active_only: bool = False, kind: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for j in self._jobs.values():
                if active_only and j["status"] not in ("queued", "running"):
                    continue
                if kind and j["kind"] != kind:
                    continue
                out.append(dict(j))
            out.sort(key=lambda x: x["created_at"], reverse=True)
            return out

    def start(self, kind: str, cfg: dict[str, Any]) -> dict[str, Any]:
        py = find_merge_python()
        with self._lock:
            if self._active_job_id:
                cur = self._jobs.get(self._active_job_id)
                if cur and cur["status"] in ("queued", "running"):
                    raise RuntimeError(
                        f"Another merge job is already running ({self._active_job_id}: {cur['kind']}). "
                        "Wait for it to finish or cancel it first."
                    )
            job_id = uuid.uuid4().hex[:10]
            job = {
                "job_id": job_id,
                "kind": kind,
                "status": "running",
                "percent": 0,
                "message": "Starting worker…",
                "created_at": _utc_now_iso(),
                "finished_at": None,
                "result": None,
                "error": None,
                "log_tail": [],
                "output_path": cfg.get("output_path"),
            }
            self._jobs[job_id] = job
            self._active_job_id = job_id

        worker_cfg = {**cfg, "operation": kind, "job_id": job_id}
        t = threading.Thread(
            target=self._run_subprocess,
            args=(job_id, py, worker_cfg),
            daemon=True,
        )
        t.start()
        return self.get(job_id) or job

    def _cleanup_part_files(self, job_id: str, output_path: Optional[str]) -> None:
        if not output_path:
            return
        try:
            out_p = Path(output_path)
            part = out_p.parent / f".{out_p.name}.{job_id}.part"
            if part.exists():
                part.unlink()
        except OSError:
            pass

    def _run_subprocess(self, job_id: str, py: str, worker_cfg: dict[str, Any]) -> None:
        cfg_file: Optional[Path] = None
        proc: Optional[subprocess.Popen[str]] = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                json.dump(worker_cfg, tf)
                cfg_file = Path(tf.name)

            proc = subprocess.Popen(
                [py, str(WORKER_SCRIPT), str(cfg_file)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            with self._lock:
                self._procs[job_id] = proc

            done_result: Optional[dict[str, Any]] = None
            err_msg: Optional[str] = None
            was_cancelled = False

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    with self._lock:
                        self._jobs[job_id]["log_tail"] = (self._jobs[job_id]["log_tail"] + [line])[-50:]
                    continue
                etype = ev.get("event")
                if etype == "progress":
                    with self._lock:
                        if self._jobs[job_id]["status"] == "running":
                            self._jobs[job_id]["percent"] = int(ev.get("percent", 0))
                            self._jobs[job_id]["message"] = str(ev.get("message", ""))
                elif etype == "log":
                    with self._lock:
                        msg = str(ev.get("message", ""))
                        self._jobs[job_id]["log_tail"] = (self._jobs[job_id]["log_tail"] + [msg])[-50:]
                elif etype == "done":
                    done_result = ev.get("result")
                elif etype == "error":
                    err_msg = str(ev.get("error") or "Worker error")
                    was_cancelled = bool(ev.get("cancelled", False))

            stderr_out = proc.stderr.read().strip() if proc.stderr else ""
            rc = proc.wait()

            with self._lock:
                job = self._jobs[job_id]
                if job["status"] == "cancelled" or was_cancelled or rc == 130:
                    job["status"] = "cancelled"
                    job["message"] = "Cancelled."
                    job["finished_at"] = _utc_now_iso()
                    self._cleanup_part_files(job_id, job.get("output_path"))
                elif done_result is not None and rc == 0:
                    job["status"] = "completed"
                    job["percent"] = 100
                    job["message"] = "Completed successfully."
                    job["result"] = done_result
                    job["finished_at"] = _utc_now_iso()
                else:
                    job["status"] = "error"
                    job["error"] = err_msg or stderr_out or f"Worker exited with code {rc}"
                    job["message"] = "Failed."
                    job["finished_at"] = _utc_now_iso()
                    self._cleanup_part_files(job_id, job.get("output_path"))
                final_job = dict(job)
                if self._active_job_id == job_id:
                    self._active_job_id = None
                self._procs.pop(job_id, None)

            if final_job["status"] == "completed" and self._on_complete:
                try:
                    self._on_complete(final_job)
                except Exception:
                    pass

        except Exception as exc:
            with self._lock:
                job = self._jobs.get(job_id)
                if job:
                    job["status"] = "error"
                    job["error"] = str(exc)
                    job["message"] = "Failed."
                    job["finished_at"] = _utc_now_iso()
                    self._cleanup_part_files(job_id, job.get("output_path"))
                if self._active_job_id == job_id:
                    self._active_job_id = None
                self._procs.pop(job_id, None)
        finally:
            if cfg_file:
                try:
                    cfg_file.unlink(missing_ok=True)
                except OSError:
                    pass

    def cancel(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            if job["status"] not in ("queued", "running"):
                return dict(job)
            job["status"] = "cancelled"
            job["message"] = "Cancelling…"
            proc = self._procs.get(job_id)
            out_path = job.get("output_path")

        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

        self._cleanup_part_files(job_id, out_path)
        with self._lock:
            job = self._jobs[job_id]
            job["status"] = "cancelled"
            job["message"] = "Cancelled."
            job["finished_at"] = _utc_now_iso()
            if self._active_job_id == job_id:
                self._active_job_id = None
            return dict(job)


# Global singleton used by app/main.py
merge_job_manager = MergeJobManager()
