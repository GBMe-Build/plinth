"""Direct Kohya_ss sdxl_train_network.py runner with live progress, Stop Early, and Forge Neo linking."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

from app.config import get_paths
from app.state import project_store


STEP_RE = re.compile(r"steps?:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+)")
EPOCH_RE = re.compile(r"epoch\s+(\d+)/(\d+)", re.IGNORECASE)
LOSS_RE = re.compile(r"(?:avr_loss|loss)\s*=\s*([0-9]+\.[0-9]+)", re.IGNORECASE)


def detect_kohya_environment() -> dict[str, Any]:
    """Auto-detect Kohya_ss directory and Python/accelerate executable."""
    kohya_candidates = [
        os.environ.get("KOHYA_DIR", ""),
        "/workspace/kohya_ss",
        "/kohya_ss",
        "/opt/kohya_ss",
    ]
    kohya_dir: Optional[Path] = None
    script_path: Optional[Path] = None

    for cand in kohya_candidates:
        if not cand:
            continue
        p = Path(cand)
        for rel in ("sd-scripts/sdxl_train_network.py", "sdxl_train_network.py"):
            sp = p / rel
            if sp.exists():
                kohya_dir = p
                script_path = sp
                break
        if script_path:
            break

    venv_candidates = [
        os.environ.get("KOHYA_VENV", ""),
        "/venv",
        "/venvs/kohya_ss",
        "/workspace/kohya_ss/venv",
    ]
    accelerate_bin: Optional[Path] = None
    python_bin: Optional[Path] = None
    for vcand in venv_candidates:
        if not vcand:
            continue
        vp = Path(vcand)
        acc = vp / "bin" / "accelerate"
        py = vp / "bin" / "python"
        if acc.exists():
            accelerate_bin = acc
            python_bin = py if py.exists() else None
            break

    return {
        "available": bool(script_path and accelerate_bin),
        "kohya_dir": str(kohya_dir) if kohya_dir else "",
        "script_path": str(script_path) if script_path else "",
        "accelerate_bin": str(accelerate_bin) if accelerate_bin else "",
        "python_bin": str(python_bin) if python_bin else "",
    }


def sync_epochs_to_forge(slug: str, output_dir: Path) -> list[dict[str, Any]]:
    """Symlink saved .safetensors epochs into /workspace/models/loras/<slug>/ for Forge Neo."""
    forge_lora_dir = get_paths()["loras"] / slug
    forge_lora_dir.mkdir(parents=True, exist_ok=True)

    epochs: list[dict[str, Any]] = []
    if not output_dir.exists():
        return epochs

    for file in sorted(output_dir.glob("*.safetensors")):
        if not file.is_file():
            continue
        link_path = forge_lora_dir / file.name
        try:
            if link_path.is_symlink() or link_path.exists():
                if link_path.is_symlink() and link_path.resolve() != file.resolve():
                    link_path.unlink()
                    link_path.symlink_to(file.resolve())
            else:
                link_path.symlink_to(file.resolve())
        except OSError:
            pass

        epochs.append(
            {
                "filename": file.name,
                "stem": file.stem,
                "path": str(file),
                "forge_path": str(link_path),
                "size_mb": round(file.stat().st_size / (1024 * 1024), 1),
                "mtime": file.stat().st_mtime,
            }
        )

    return epochs


def list_sample_images(output_dir: Path) -> list[dict[str, Any]]:
    """Return generated per-epoch preview images from <output_dir>/sample/."""
    sample_dir = output_dir / "sample"
    if not sample_dir.exists():
        return []
    images: list[dict[str, Any]] = []
    for file in sorted(sample_dir.iterdir()):
        if file.is_file() and file.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            images.append(
                {
                    "filename": file.name,
                    "mtime": file.stat().st_mtime,
                }
            )
    return images


def build_forge_prompt(filename: str, trigger_word: str, model_family: str = "pony", weight: float = 0.8) -> str:
    """Build a ready-to-paste Forge Neo test prompt with <lora:...> tag."""
    stem = Path(filename).stem
    if model_family == "pony":
        return f"<lora:{stem}:{weight}>, {trigger_word}, photo, realistic, natural window lighting, sharp focus, 85mm lens"
    return f"<lora:{stem}:{weight}>, {trigger_word}, photorealistic photograph, natural lighting, sharp focus"


class TrainingRunner:
    """Manages active Kohya SDXL training subprocesses with Stop Early support."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._logs: dict[str, deque[str]] = {}

    def get_status(self, slug: str) -> dict[str, Any]:
        project = project_store.load_project(slug)
        dirs = project_store.ensure_project_dirs(slug)
        epochs = sync_epochs_to_forge(slug, dirs["output"])
        samples = list_sample_images(dirs["output"])

        trigger = (project or {}).get("trigger_word", "ohwx")
        family = (project or {}).get("model_family", "pony")
        for ep in epochs:
            ep["forge_prompt"] = build_forge_prompt(ep["filename"], trigger, family)

        with self._lock:
            state = dict(
                self._states.get(
                    slug,
                    {
                        "status": "idle",
                        "current_step": 0,
                        "total_steps": 0,
                        "current_epoch": 0,
                        "total_epochs": 0,
                        "loss": None,
                        "percent": 0.0,
                        "started_at": None,
                        "finished_at": None,
                        "error": None,
                        "command": "",
                    },
                )
            )
            logs = list(self._logs.get(slug, deque()))

        state["epochs"] = epochs
        state["samples"] = samples
        state["logs"] = logs
        state["kohya_env"] = detect_kohya_environment()
        return state

    def list_active(self) -> list[dict[str, Any]]:
        """Return summaries of training runs that are still running or stopping."""
        active: list[dict[str, Any]] = []
        with self._lock:
            for slug, st in self._states.items():
                status = st.get("status")
                if status not in ("running", "stopping"):
                    continue
                proc = self._procs.get(slug)
                if proc is not None and proc.poll() is not None:
                    # Process already exited; monitor thread will finalize status shortly.
                    continue
                active.append(
                    {
                        "slug": slug,
                        "status": status,
                        "current_step": st.get("current_step", 0),
                        "total_steps": st.get("total_steps", 0),
                        "current_epoch": st.get("current_epoch", 0),
                        "total_epochs": st.get("total_epochs", 0),
                        "percent": st.get("percent", 0.0),
                        "started_at": st.get("started_at"),
                    }
                )
        return active

    def start_training(
        self,
        slug: str,
        training_toml_path: Path,
        plan: dict[str, Any],
        dry_run: bool = False,
        startup_messages: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if slug in self._procs and self._procs[slug].poll() is None:
                raise RuntimeError("Training is already running for this project.")

        kohya_env = detect_kohya_environment()
        if not dry_run and not kohya_env["available"]:
            raise RuntimeError(
                "Kohya_ss (sdxl_train_network.py + accelerate) was not found in this environment. "
                "On RunPod with ghcr.io/ashleykleynhans/kohya:cu128-py311-28.1.0 it is detected automatically."
            )

        dirs = project_store.ensure_project_dirs(slug)
        cmd = [
            kohya_env["accelerate_bin"] or "accelerate",
            "launch",
            "--num_cpu_threads_per_process",
            "2",
            kohya_env["script_path"] or "sdxl_train_network.py",
            "--config_file",
            str(training_toml_path),
        ]

        initial_state = {
            "status": "completed" if dry_run else "running",
            "current_step": 0,
            "total_steps": int(plan.get("total_steps", 0)),
            "current_epoch": 0,
            "total_epochs": int(plan.get("epochs", 10)),
            "loss": None,
            "percent": 100.0 if dry_run else 0.0,
            "started_at": time.time(),
            "finished_at": time.time() if dry_run else None,
            "error": None,
            "command": " ".join(cmd),
        }
        with self._lock:
            self._states[slug] = initial_state
            self._logs[slug] = deque(maxlen=400)
            self._logs[slug].append(f"$ {' '.join(cmd)}")
            for msg in startup_messages or []:
                self._logs[slug].append(msg)

        if dry_run:
            self._logs[slug].append("Dry run completed — configuration files generated and validated.")
            return self.get_status(slug)

        log_file = dirs["logs"] / "kohya_train.log"
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=kohya_env["kohya_dir"] or None,
            start_new_session=True,
        )
        with self._lock:
            self._procs[slug] = proc

        thread = threading.Thread(
            target=self._monitor_process,
            args=(slug, proc, dirs["output"], log_file),
            daemon=True,
        )
        thread.start()
        return self.get_status(slug)

    def _monitor_process(
        self,
        slug: str,
        proc: subprocess.Popen[str],
        output_dir: Path,
        log_file: Path,
    ) -> None:
        try:
            with log_file.open("w", encoding="utf-8") as lf:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    lf.write(line + "\n")
                    lf.flush()
                    self._parse_log_line(slug, line)
                    sync_epochs_to_forge(slug, output_dir)

            rc = proc.wait()
            sync_epochs_to_forge(slug, output_dir)
            with self._lock:
                st = self._states.get(slug)
                if st:
                    st["finished_at"] = time.time()
                    if st["status"] == "stopping":
                        st["status"] = "stopped"
                    elif rc == 0:
                        st["status"] = "completed"
                        st["percent"] = 100.0
                    else:
                        st["status"] = "error"
                        st["error"] = f"Kohya exited with status {rc}. Check the training log drawer for details."
        except Exception as exc:
            with self._lock:
                st = self._states.get(slug)
                if st:
                    st["status"] = "error"
                    st["error"] = f"{type(exc).__name__}: {exc}"
                    st["finished_at"] = time.time()

    def _parse_log_line(self, slug: str, line: str) -> None:
        with self._lock:
            if slug in self._logs:
                self._logs[slug].append(line)
            st = self._states.get(slug)
            if not st:
                return

            m_step = STEP_RE.search(line)
            if m_step:
                cur = int(m_step.group(1))
                tot = int(m_step.group(2))
                st["current_step"] = cur
                if tot > 0:
                    st["total_steps"] = tot
                    st["percent"] = round(min(100.0, (cur / tot) * 100.0), 1)

            m_ep = EPOCH_RE.search(line)
            if m_ep:
                st["current_epoch"] = int(m_ep.group(1))
                st["total_epochs"] = int(m_ep.group(2))

            m_loss = LOSS_RE.search(line)
            if m_loss:
                try:
                    st["loss"] = float(m_loss.group(1))
                except ValueError:
                    pass

    def stop_training(self, slug: str) -> dict[str, Any]:
        """Gracefully terminate Kohya while keeping all already-saved epoch checkpoints."""
        with self._lock:
            proc = self._procs.get(slug)
            st = self._states.get(slug)
            if not proc or proc.poll() is not None:
                return self.get_status(slug)
            if st:
                st["status"] = "stopping"
            if slug in self._logs:
                self._logs[slug].append("[Studio] Stop Training requested — terminating Kohya cleanly and keeping saved epochs...")

        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass

        return self.get_status(slug)


training_runner = TrainingRunner()
