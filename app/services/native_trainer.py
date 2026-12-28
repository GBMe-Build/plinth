"""Plinth Native Training Runner — manages native_train_worker.py subprocesses & JSON telemetry."""

from __future__ import annotations

import json
import re
import os
import signal
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

from app.config import get_paths
from app.services.gpu_coordinator import gpu_coordinator
from app.services.native_engine import find_native_python
from app.services.trainer import (
    build_forge_prompt,
    list_sample_images,
    sync_epochs_to_forge,
)
from app.services.training_plan import resolve_training_routine
from app.state import project_store




def clear_previous_epoch_files(slug: str, output_dir: Path) -> list[str]:
    """Delete LoRA files left by earlier runs of this project before a fresh re-run.

    Removes <slug>.safetensors, <slug>-<epoch:06d>.safetensors and <slug>-step<N>.safetensors
    from the project output dir, plus their mirrors (symlinks or copies) in
    /workspace/models/loras/<slug>/, so stale epochs from a previous run (e.g. higher epoch
    numbers when the new run has fewer epochs) are never listed or loaded.
    """
    pattern = re.compile(rf"^{re.escape(slug)}(?:-\d{{6}}|-step\d+)?\.safetensors$")
    removed: list[str] = []
    dirs = [output_dir]
    try:
        dirs.append(get_paths()["loras"] / slug)
    except Exception:
        pass
    for d in dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if not pattern.match(f.name):
                continue
            if not (f.is_file() or f.is_symlink()):
                continue
            try:
                f.unlink()
                removed.append(str(f))
            except OSError:
                pass
    scores_file = output_dir / "epoch_scores.json"
    if scores_file.is_file():
        try:
            scores_file.unlink()
        except OSError:
            pass
    return removed

class NativeTrainingRunner:
    """Manages Plinth Native SDXL/Pony LoRA training runs with structured JSON telemetry & Stop Early."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._logs: dict[str, deque[str]] = {}
        self._stop_flags: dict[str, Path] = {}

    def get_status(self, slug: str) -> dict[str, Any]:
        project = project_store.load_project(slug)
        dirs = project_store.ensure_project_dirs(slug)
        epochs = sync_epochs_to_forge(slug, dirs["output"])
        samples = list_sample_images(dirs["output"])

        trigger = (project or {}).get("trigger_word", "ohwx")
        family = (project or {}).get("model_family", "sdxl")

        # Load persisted per-epoch face similarity scores + recommended best epoch (if present)
        persisted_scores: dict[int, float] = {}
        persisted_best: Optional[int] = None
        persisted_filenames: dict[str, int] = {}
        scores_file = dirs["output"] / "epoch_scores.json"
        if scores_file.is_file():
            try:
                sdata = json.loads(scores_file.read_text(encoding="utf-8"))
                for k, v in (sdata.get("epoch_scores") or {}).items():
                    try:
                        persisted_scores[int(k)] = float(v)
                    except (TypeError, ValueError):
                        pass
                if sdata.get("recommended_best_epoch") is not None:
                    persisted_best = int(sdata["recommended_best_epoch"])
                for k_ep, fname in (sdata.get("epoch_filenames") or {}).items():
                    try:
                        persisted_filenames[str(fname)] = int(k_ep)
                    except (TypeError, ValueError):
                        pass
            except Exception:
                pass

        for ep in epochs:
            ep["forge_prompt"] = build_forge_prompt(ep["filename"], trigger, family)

        with self._lock:
            state = dict(
                self._states.get(
                    slug,
                    {
                        "engine": "native",
                        "status": "idle",
                        "current_step": 0,
                        "total_steps": 0,
                        "current_epoch": 0,
                        "total_epochs": 0,
                        "loss": None,
                        "ema_loss": None,
                        "grad_norm": None,
                        "vram_gb": None,
                        "step_ms": None,
                        "steps_per_sec": None,
                        "eta_sec": None,
                        "stage": "",
                        "training_routine": "",
                        "cache_phase": "",
                        "cache_hit": False,
                        "loss_history": [],
                        "percent": 0.0,
                        "started_at": None,
                        "finished_at": None,
                        "error": None,
                        "command": "",
                    },
                )
            )
            logs = list(self._logs.get(slug, deque()))

        # Merge live & persisted face-similarity scores onto state and individual epoch entries
        merged_scores: dict[int, float] = dict(persisted_scores)
        for k, v in (state.get("epoch_scores") or {}).items():
            try:
                merged_scores[int(k)] = float(v)
            except (TypeError, ValueError):
                pass
        best_epoch = state.get("recommended_best_epoch")
        if best_epoch is None:
            best_epoch = persisted_best
        if best_epoch is None and merged_scores:
            best_epoch = max(sorted(merged_scores.keys()), key=lambda e: merged_scores[e])

        ep_num_re = re.compile(rf"^{re.escape(slug)}-(\d{{6}})\.safetensors$")
        final_ep_guess = int(state.get("total_epochs") or 0) or (max(merged_scores.keys()) if merged_scores else 0)
        for ep in epochs:
            fname = ep["filename"]
            ep_num: Optional[int] = persisted_filenames.get(fname)
            if ep_num is None:
                m_ep = ep_num_re.match(fname)
                if m_ep:
                    ep_num = int(m_ep.group(1))
                elif fname == f"{slug}.safetensors" and final_ep_guess > 0:
                    ep_num = final_ep_guess
            ep["epoch_number"] = ep_num
            ep["face_similarity"] = merged_scores.get(ep_num) if ep_num is not None else None
            ep["is_recommended_best"] = bool(best_epoch is not None and ep_num == int(best_epoch))

        state["engine"] = "native"
        state["epochs"] = epochs
        state["samples"] = samples
        state["logs"] = logs
        state["epoch_scores"] = {str(k): v for k, v in sorted(merged_scores.items())}
        state["recommended_best_epoch"] = int(best_epoch) if best_epoch is not None else None
        state["resume_available"] = (dirs["output"] / "resume_state.pt").is_file()
        return state

    def list_active(self) -> list[dict[str, Any]]:
        with self._lock:
            active: list[dict[str, Any]] = []
            for slug, st in self._states.items():
                if st.get("status") in ("running", "stopping"):
                    active.append(
                        {
                            "slug": slug,
                            "engine": "native",
                            "status": st.get("status"),
                            "current_step": st.get("current_step", 0),
                            "total_steps": st.get("total_steps", 0),
                            "current_epoch": st.get("current_epoch", 0),
                            "total_epochs": st.get("total_epochs", 0),
                            "percent": st.get("percent", 0.0),
                        }
                    )
            return active

    def has_state(self, slug: str) -> bool:
        with self._lock:
            return slug in self._states

    def start_training(
        self,
        slug: str,
        project: dict[str, Any],
        subset_dir: Path,
        plan: dict[str, Any],
        overrides: Optional[dict[str, Any]] = None,
        dry_run: bool = False,
        startup_messages: Optional[list[str]] = None,
    ) -> dict[str, Any]:
        with self._lock:
            existing = self._procs.get(slug)
            if existing and existing.poll() is None:
                raise RuntimeError("Plinth Native training is already running for this project.")
            if existing and existing.poll() is not None:
                self._procs.pop(slug, None)

        dirs = project_store.ensure_project_dirs(slug)
        paths = get_paths()
        ov = overrides or {}

        stop_flag = Path(tempfile.gettempdir()) / f"plinth_native_train_stop_{slug}_{os.getpid()}.flag"
        stop_flag.unlink(missing_ok=True)

        resolved_optimizer = str(
            ov.get("optimizer") or ov.get("optimizer_type") or plan.get("optimizer_type") or ""
        ).strip()
        resolved_lr_scheduler = str(
            ov.get("lr_scheduler") or plan.get("lr_scheduler") or "cosine"
        ).strip()
        resolved_loss_type = str(
            ov.get("loss_type") or plan.get("loss_type") or ""
        ).strip()
        resolved_tag_dropout = (
            float(ov["tag_dropout_rate"])
            if ov.get("tag_dropout_rate") is not None
            else (
                float(ov["caption_tag_dropout_rate"])
                if ov.get("caption_tag_dropout_rate") is not None
                else float(plan.get("caption_tag_dropout_rate", 0.0))
            )
        )
        resolved_grad_accum = max(
            1,
            int(ov.get("grad_accum_steps") or plan.get("grad_accum_steps", 1)),
        )
        resolved_te_freeze_ratio = (
            float(ov["te_freeze_ratio"])
            if ov.get("te_freeze_ratio") is not None
            else float(plan.get("te_freeze_ratio", 0.0))
        )
        raw_gc_ov = ov.get("gradient_checkpointing")
        if isinstance(raw_gc_ov, bool):
            resolved_grad_ckpt: Any = "on" if raw_gc_ov else "off"
        elif str(raw_gc_ov or "").strip().lower() in ("on", "off"):
            resolved_grad_ckpt = str(raw_gc_ov).strip().lower()
        elif "gradient_checkpointing" in plan:
            resolved_grad_ckpt = "on" if bool(plan["gradient_checkpointing"]) else "off"
        else:
            resolved_grad_ckpt = "auto"

        worker_cfg: dict[str, Any] = {
            "slug": slug,
            "subset_dir": str(subset_dir),
            "output_dir": str(dirs["output"]),
            "train_cache_dir": str(paths["train_cache"]),
            "stop_flag_path": str(stop_flag),
            "base_model_path": str(project.get("base_model_path") or ""),
            "vae_path": str(project.get("vae_path") or "") if project.get("vae_mode") != "baked" else "",
            "model_family": str(project.get("model_family") or "sdxl"),
            "training_goal": str(project.get("training_goal") or "person"),
            "training_routine": resolve_training_routine(ov.get("training_routine"), project.get("training_goal")),
            "dataset_sha256": str(project.get("dataset_sha256") or ""),
            "resolution_width": int(plan.get("resolution_width", 832)),
            "resolution_height": int(plan.get("resolution_height", 1152)),
            "enable_bucket": bool(plan.get("enable_bucket", True)),
            "bucket_no_upscale": bool(ov.get("bucket_no_upscale") if ov.get("bucket_no_upscale") is not None else plan.get("bucket_no_upscale", True)),
            "max_bucket_area": int(plan.get("max_bucket_area", 0)),
            "repeats": int(plan.get("repeats", 10)),
            "epochs": int(plan.get("epochs", 10)),
            "batch_size": int(plan.get("batch_size", 2)),
            "grad_accum_steps": resolved_grad_accum,
            "unet_lr": float(plan.get("unet_lr", 1e-4)),
            "text_encoder_lr": float(plan.get("text_encoder_lr", 0.0)),
            "te_freeze_ratio": resolved_te_freeze_ratio,
            "network_dim": int(plan.get("network_dim", 32)),
            "network_alpha": int(plan.get("network_alpha", 16)),
            "use_locon": bool(plan.get("use_locon", False)),
            "conv_dim": int(plan.get("conv_dim", 16)),
            "conv_alpha": int(plan.get("conv_alpha", 8)),
            "min_snr_gamma": float(plan.get("min_snr_gamma", 5.0)),
            "keep_tokens": int(plan.get("keep_tokens", 1)),
            "save_every_n_epochs": int(plan.get("save_every_n_epochs", 1)),
            "sample_every_n_epochs": int(plan.get("sample_every_n_epochs", 1)),
            "sample_prompts": list(project.get("sample_prompts") or []),
            "noise_offset": float(plan.get("noise_offset", 0.0)),
            "caption_dropout_rate": float(plan.get("caption_dropout_rate", 0.05)),
            "caption_tag_dropout_rate": resolved_tag_dropout,
            "tag_dropout_rate": resolved_tag_dropout,
            "lr_warmup_percent": float(plan.get("lr_warmup_percent", 10.0)),
            "optimizer": resolved_optimizer,
            "optimizer_type": resolved_optimizer,
            "lr_scheduler": resolved_lr_scheduler,
            "loss_type": resolved_loss_type,
            "huber_schedule": str(ov.get("huber_schedule") or plan.get("huber_schedule") or "snr").strip().lower(),
            "huber_c": float(ov["huber_c"]) if ov.get("huber_c") is not None else float(plan.get("huber_c", 0.1)),
            "ip_noise_gamma": float(ov["ip_noise_gamma"]) if ov.get("ip_noise_gamma") is not None else float(plan.get("ip_noise_gamma", 0.0)),
            "flip_aug": bool(ov["flip_aug"]) if ov.get("flip_aug") is not None else bool(plan.get("flip_aug", False)),
            "network_dropout": float(ov["network_dropout"]) if ov.get("network_dropout") is not None else float(plan.get("network_dropout", 0.0)),
            "enable_face_loss_mask": bool(ov["enable_face_loss_mask"]) if ov.get("enable_face_loss_mask") is not None else bool(plan.get("enable_face_loss_mask", project.get("training_goal", "person") == "person")),
            "face_loss_weight": float(ov["face_loss_weight"]) if ov.get("face_loss_weight") is not None else float(plan.get("face_loss_weight", 2.25)),
            "ema_decay": float(ov["ema_decay"]) if ov.get("ema_decay") is not None else float(plan.get("ema_decay", 0.995)),
            "shuffle_tags": bool(ov.get("shuffle_tags", plan.get("shuffle_tags", False))),
            "gradient_checkpointing": resolved_grad_ckpt,
            "vram_tier": str(plan.get("vram_tier", "")),
            "vae_encode_batch": int(plan.get("vae_encode_batch", 4)),
            "preview_vae_dtype": str(plan.get("preview_vae_dtype", "fp32")),
            "resume_from": str(ov.get("resume_from") or ""),
            "preference_manifest_path": str(ov.get("preference_manifest_path") or project.get("preference_manifest_path") or ""),
            "output_name": str(ov.get("output_name") or project.get("preference_output_name") or ""),
            "seed": int(ov.get("seed", 42)),
        }

        cfg_path = dirs["config"] / "native_train_config.json"
        cfg_path.write_text(json.dumps(worker_cfg, indent=2), encoding="utf-8")

        py_bin = find_native_python()
        worker_script = Path(__file__).resolve().parent / "native_train_worker.py"
        cmd = [py_bin, "-u", str(worker_script), "--config", str(cfg_path)]
        cmd_str = " ".join(cmd)

        log_buf: deque[str] = deque(maxlen=400)
        for msg in (startup_messages or []):
            log_buf.append(msg)

        initial_state: dict[str, Any] = {
            "engine": "native",
            "status": "dry_run" if dry_run else "running",
            "current_step": 0,
            "total_steps": int(plan.get("total_steps", 0)),
            "current_epoch": 0,
            "total_epochs": int(plan.get("epochs", 0)),
            "loss": None,
            "ema_loss": None,
            "grad_norm": None,
            "vram_gb": None,
            "step_ms": None,
            "steps_per_sec": None,
            "eta_sec": None,
            "stage": "Initializing",
            "training_routine": worker_cfg["training_routine"],
            "cache_phase": "starting",
            "cache_hit": False,
            "loss_history": [],
            "percent": 0.0,
            "started_at": time.time(),
            "finished_at": time.time() if dry_run else None,
            "error": None,
            "command": cmd_str,
        }

        if dry_run:
            log_buf.append("[Dry Run] Generated native_train_config.json without launching worker.")
            log_buf.append(f"[Dry Run] Command: {cmd_str}")
            with self._lock:
                self._states[slug] = initial_state
                self._logs[slug] = log_buf
            return self.get_status(slug)

        if not worker_cfg["base_model_path"] or not Path(worker_cfg["base_model_path"]).is_file():
            raise RuntimeError(
                f"Base checkpoint not found: {worker_cfg['base_model_path'] or '(none selected)'}"
            )

        # Fresh re-run (not resuming): clear epoch files from earlier runs first.
        resume_from = worker_cfg["resume_from"]
        if not (resume_from and Path(resume_from).is_file()):
            removed = clear_previous_epoch_files(slug, dirs["output"])
            if removed:
                msg = f"[Plinth Native] Cleared {len(removed)} epoch file(s) from earlier run(s) before re-run."
                log_buf.append(msg)
                startup_messages = list(startup_messages or []) + [msg]

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PLINTH_NATIVE_EXTRAS"] = str(paths["native_extras"])
        extras_str = str(paths["native_extras"])
        env["PYTHONPATH"] = f"{extras_str}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else extras_str

        log_file = dirs["logs"] / "native_training.log"
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )

        with self._lock:
            self._procs[slug] = proc
            self._states[slug] = initial_state
            self._logs[slug] = log_buf
            self._stop_flags[slug] = stop_flag

        t = threading.Thread(
            target=self._monitor_process,
            args=(slug, proc, log_file, stop_flag),
            daemon=True,
        )
        t.start()
        return self.get_status(slug)

    def _monitor_process(
        self,
        slug: str,
        proc: subprocess.Popen[str],
        log_file: Path,
        stop_flag: Path,
    ) -> None:
        with log_file.open("a", encoding="utf-8") as lf:
            lf.write(f"\n=== Plinth Native Training started at {time.ctime()} ===\n")
            if proc.stdout:
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\n")
                    lf.write(line + "\n")
                    lf.flush()
                    if line.startswith("PLINTH_EVENT:"):
                        self._handle_event(slug, line[len("PLINTH_EVENT:") :])
                    else:
                        with self._lock:
                            self._logs[slug].append(line)

        rc = proc.wait()
        stop_flag.unlink(missing_ok=True)
        any_active = False
        with self._lock:
            if self._procs.get(slug) is proc:
                self._procs.pop(slug, None)
            if self._stop_flags.get(slug) == stop_flag:
                self._stop_flags.pop(slug, None)
            st = self._states.get(slug)
            if st:
                st["finished_at"] = time.time()
                if st["status"] in ("stopping", "stopped"):
                    st["status"] = "stopped"
                    if not st.get("stage") or "stopping" in str(st.get("stage")).lower():
                        st["stage"] = "Stopped Early"
                elif rc == 0:
                    st["status"] = "completed"
                    st["stage"] = "Completed"
                    st["percent"] = 100.0
                else:
                    st["status"] = "error"
                    st["stage"] = "Error"
                    if not st.get("error"):
                        st["error"] = f"Plinth Native trainer exited with code {rc}. Check the training log."
            any_active = any(s.get("status") in ("running", "stopping") for s in self._states.values())

        if not any_active:
            try:
                gpu_coordinator.release_heavy_task("training")
            except Exception:
                pass

        # Sync epochs to /workspace/models/loras/<slug>/ immediately on finish
        try:
            dirs = project_store.ensure_project_dirs(slug)
            sync_epochs_to_forge(slug, dirs["output"])
        except Exception:
            pass

    def _handle_event(self, slug: str, raw_json: str) -> None:
        try:
            ev = json.loads(raw_json)
        except Exception:
            return
        etype = ev.get("event")
        with self._lock:
            st = self._states.get(slug)
            if not st:
                return
            if etype == "cache":
                phase = ev.get("phase", "")
                hit = bool(ev.get("cache_hit", False))
                done = int(ev.get("done", 0))
                total = int(ev.get("total", 0))
                st["cache_phase"] = phase
                st["cache_hit"] = hit
                if phase == "loading_model":
                    st["stage"] = "Loading checkpoint…"
                elif phase == "latents":
                    st["stage"] = "Latent cache hit!" if hit else f"Caching latents ({done}/{total})"
                elif phase == "text_encoders":
                    st["stage"] = "TE cache hit!" if hit else f"Caching captions ({done}/{total})"
            elif etype == "started":
                st["total_steps"] = int(ev.get("total_steps", st["total_steps"]))
                st["total_epochs"] = int(ev.get("total_epochs", st["total_epochs"]))
                st["stage"] = "Training"
                st["cache_phase"] = "done"
            elif etype == "step":
                step = int(ev.get("step", st["current_step"]))
                total = max(1, int(ev.get("total_steps", st["total_steps"]) or 1))
                st["current_step"] = step
                st["total_steps"] = total
                st["current_epoch"] = int(ev.get("epoch", st["current_epoch"]))
                st["total_epochs"] = int(ev.get("total_epochs", st["total_epochs"]))
                st["loss"] = ev.get("loss")
                st["ema_loss"] = ev.get("ema_loss")
                st["grad_norm"] = ev.get("grad_norm")
                st["vram_gb"] = ev.get("vram_gb")
                st["step_ms"] = ev.get("step_ms")
                st["steps_per_sec"] = ev.get("steps_per_sec")
                st["eta_sec"] = ev.get("eta_sec")
                st["stage"] = ev.get("stage") or "Training"
                st["percent"] = round(min(100.0, (step / total) * 100.0), 1)
                hist = st.setdefault("loss_history", [])
                if ev.get("ema_loss") is not None:
                    hist.append({"step": step, "loss": ev.get("loss"), "ema": ev.get("ema_loss")})
                    if len(hist) > 120:
                        del hist[:-120]
            elif etype == "epoch_saved":
                st["current_epoch"] = int(ev.get("epoch", st["current_epoch"]))
                try:
                    dirs = project_store.ensure_project_dirs(slug)
                    sync_epochs_to_forge(slug, dirs["output"])
                except Exception:
                    pass
            elif etype == "sample_saved":
                # get_status() scans <output_dir>/sample automatically; just keep stage fresh
                st["last_sample"] = ev.get("filename") or ""
            elif etype == "epoch_scored":
                scores = st.setdefault("epoch_scores", {})
                if isinstance(ev.get("epoch_scores"), dict):
                    for k, v in ev["epoch_scores"].items():
                        scores[str(k)] = v
                elif ev.get("epoch") is not None and ev.get("face_similarity") is not None:
                    scores[str(ev["epoch"])] = float(ev["face_similarity"])
                if ev.get("recommended_best_epoch") is not None:
                    st["recommended_best_epoch"] = int(ev["recommended_best_epoch"])
            elif etype == "stage":
                st["stage"] = ev.get("stage") or st.get("stage") or "Training"
            elif etype == "error":
                st["error"] = ev.get("message") or "Unknown native training error"

    def _kill_process_group(self, proc: subprocess.Popen[str], sig: int) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except ProcessLookupError:
            return
        except Exception:
            try:
                proc.send_signal(sig)
            except Exception:
                pass

    def _finalize_stopped(
        self,
        slug: str,
        proc: Optional[subprocess.Popen[str]],
        stop_flag: Optional[Path],
        stage_label: str = "Stopped Early",
    ) -> None:
        if stop_flag:
            try:
                stop_flag.unlink(missing_ok=True)
            except OSError:
                pass
        any_active = False
        with self._lock:
            if proc is None or self._procs.get(slug) is proc:
                self._procs.pop(slug, None)
            if stop_flag is None or self._stop_flags.get(slug) == stop_flag:
                self._stop_flags.pop(slug, None)
            st = self._states.get(slug)
            if st and st.get("status") in ("running", "stopping"):
                st["status"] = "stopped"
                st["stage"] = stage_label
                st["finished_at"] = time.time()
            any_active = any(s.get("status") in ("running", "stopping") for s in self._states.values())
        if not any_active:
            try:
                gpu_coordinator.release_heavy_task("training")
            except Exception:
                pass

    def _escalate_stop(self, slug: str, proc: subprocess.Popen[str], stop_flag: Optional[Path]) -> None:
        """Wait for graceful SIGUSR1 exit, then escalate to SIGTERM -> SIGKILL so Stop never hangs."""
        deadline_usr1 = time.monotonic() + 6.0
        while time.monotonic() < deadline_usr1:
            if proc.poll() is not None:
                self._finalize_stopped(slug, proc, stop_flag, "Stopped Early")
                return
            time.sleep(0.25)

        with self._lock:
            if slug in self._logs:
                self._logs[slug].append("[Plinth Native] Worker still running after 6s — sending SIGTERM…")
            st = self._states.get(slug)
            if st and st.get("status") == "stopping":
                st["stage"] = "Terminating worker…"
        self._kill_process_group(proc, signal.SIGTERM)

        deadline_term = time.monotonic() + 3.0
        while time.monotonic() < deadline_term:
            if proc.poll() is not None:
                self._finalize_stopped(slug, proc, stop_flag, "Stopped Early")
                return
            time.sleep(0.2)

        with self._lock:
            if slug in self._logs:
                self._logs[slug].append("[Plinth Native] Worker still running after SIGTERM — force-killing (SIGKILL)…")
        self._kill_process_group(proc, signal.SIGKILL)
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass
        self._finalize_stopped(slug, proc, stop_flag, "Force Stopped")

    def stop_training(self, slug: str) -> dict[str, Any]:
        force_now = False
        with self._lock:
            proc = self._procs.get(slug)
            st = self._states.get(slug)
            stop_flag = self._stop_flags.get(slug)
            if not proc or proc.poll() is not None:
                # Clear any stale state so a new run is never blocked
                self._procs.pop(slug, None)
                self._stop_flags.pop(slug, None)
                if st and st.get("status") in ("running", "stopping"):
                    st["status"] = "stopped"
                    st["stage"] = "Stopped Early"
                    st["finished_at"] = time.time()
                stale = True
            else:
                stale = False
                force_now = bool(st and st.get("status") == "stopping")
                if st:
                    st["status"] = "stopping"
                    st["stage"] = "Force stopping…" if force_now else "Saving checkpoint & stopping…"
                if slug in self._logs:
                    self._logs[slug].append(
                        "[Plinth Native] Force Stop requested — terminating process group immediately…"
                        if force_now
                        else "[Plinth Native] Stop Training requested — saving checkpoint & stopping…"
                    )

        if stale:
            if stop_flag:
                try:
                    stop_flag.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                gpu_coordinator.release_heavy_task("training")
            except Exception:
                pass
            return self.get_status(slug)

        if stop_flag:
            try:
                stop_flag.write_text("stop", encoding="utf-8")
            except OSError:
                pass

        if force_now and proc is not None:
            self._kill_process_group(proc, signal.SIGKILL)
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
            self._finalize_stopped(slug, proc, stop_flag, "Force Stopped")
            return self.get_status(slug)

        if proc is not None:
            try:
                proc.send_signal(signal.SIGUSR1)
            except Exception:
                self._kill_process_group(proc, signal.SIGTERM)
            threading.Thread(
                target=self._escalate_stop,
                args=(slug, proc, stop_flag),
                daemon=True,
            ).start()
        return self.get_status(slug)


native_trainer = NativeTrainingRunner()
