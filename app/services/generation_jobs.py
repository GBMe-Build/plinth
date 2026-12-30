"""Background async job manager for Plinth Native generation & Hires Fix.

Eliminates RunPod/Cloudflare 100-second HTTP 524 proxy timeouts by returning a
job ID immediately and letting the browser poll fast status snapshots until
completion, cancellation, or error.
"""

from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from app.routes_merge import record_generate_active_state
from app.services.gallery_store import gallery_store
from app.services.gpu_coordinator import GpuBusyError, gpu_coordinator
from app.services.native_engine import native_engine
from app.services.native_prompt import extract_loras_and_clean_prompt
from app.services.safetensors_io import resolve_clip_skip


def build_txt2img_response(
    payload: dict[str, Any],
    res: dict[str, Any],
    *,
    ckpt: str = "",
    vae: str = "",
    mods: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Save generated images to the persistent gallery and build the API response dict."""
    ov = payload.get("override_settings") or {}
    mods_list = list(mods or [])
    images = res.get("images") or []
    all_seeds = res.get("all_seeds") or [res.get("seed", 0)]
    infotexts = res.get("infotexts") or []
    clean_prompt, merged_loras = extract_loras_and_clean_prompt(
        payload.get("prompt", ""),
        extra_loras=payload.get("loras") or [],
    )
    ckpt_name = Path(res.get("checkpoint_path") or ckpt or "").name

    gallery_entries: list[dict[str, Any]] = []
    for i, b64 in enumerate(images):
        used_seed = int(all_seeds[i]) if i < len(all_seeds) else int(all_seeds[0])
        params_text = infotexts[i] if i < len(infotexts) else ""
        img_bytes = base64.b64decode(b64)
        recipe = {
            "checkpoint": ckpt_name,
            "vae": Path(res["vae_path"]).name
            if res.get("vae_path")
            else (vae if str(vae).lower() not in ("automatic", "none") else ""),
            "modules": [Path(m).name for m in (res.get("module_paths") or mods_list)],
            "prompt": clean_prompt,
            "negative_prompt": payload.get("negative_prompt", ""),
            "loras": merged_loras,
            "sampler_name": payload.get("sampler_name") or "Euler a",
            "scheduler": payload.get("scheduler") or "Automatic",
            "steps": int(payload.get("steps", 28)),
            "cfg_scale": float(payload.get("cfg_scale", 6.5)),
            "clip_skip": resolve_clip_skip(payload.get("clip_skip") or ov.get("CLIP_stop_at_last_layers"), model_family=payload.get("model_family"), checkpoint_path=res.get("checkpoint_path"), filename=ckpt_name),
            "width": int(payload.get("width", 832)),
            "height": int(payload.get("height", 1152)),
            "seed": used_seed,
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
        }
        saved = gallery_store.save_item(
            image_bytes=img_bytes,
            recipe=recipe,
            engine="native",
            label="Hires Fix" if recipe["enable_hr"] else "Generated",
            parameters_text=params_text,
        )
        gallery_entries.append(
            {
                "id": saved["id"],
                "filename": saved["filename"],
                "url": saved["url"],
                "thumb_url": saved.get("thumb_url") or f"/api/gallery/thumb/{saved['filename']}",
                "width": saved["width"],
                "height": saved["height"],
                "seed": used_seed,
            }
        )

    parsed_info = {
        "seed": all_seeds[0] if all_seeds else 0,
        "all_seeds": all_seeds,
        "infotexts": infotexts,
        "engine": "native",
        "notes": res.get("notes") or [],
    }
    return {
        "images": images,
        "info": json.dumps(parsed_info),
        "parsed_info": parsed_info,
        "gallery": gallery_entries,
        "engine": "native",
    }


def build_hires_fix_response(body: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
    """Save Hires Fix output to the persistent gallery and build the API response dict."""
    images = res.get("images") or []
    used_seed = int(res.get("seed", body.get("seed", 0)))
    infotexts = res.get("infotexts") or []
    clean_prompt, merged_loras = extract_loras_and_clean_prompt(
        body.get("prompt", ""),
        extra_loras=body.get("loras") or [],
    )
    ckpt_name = Path(res.get("checkpoint_path") or body.get("checkpoint") or "").name

    gallery_entries: list[dict[str, Any]] = []
    for i, b64 in enumerate(images):
        img_bytes = base64.b64decode(b64)
        recipe = {
            "checkpoint": ckpt_name,
            "vae": Path(res["vae_path"]).name if res.get("vae_path") else "",
            "modules": [Path(m).name for m in (res.get("module_paths") or [])],
            "prompt": clean_prompt,
            "negative_prompt": body.get("negative_prompt", ""),
            "loras": merged_loras,
            "sampler_name": body.get("sampler_name") or "Euler a",
            "scheduler": body.get("scheduler") or "Automatic",
            "steps": int(body.get("steps", 28)),
            "cfg_scale": float(body.get("cfg_scale", 6.5)),
            "clip_skip": resolve_clip_skip(body.get("clip_skip"), model_family=body.get("model_family"), checkpoint_path=res.get("checkpoint_path"), filename=ckpt_name),
            "width": int(res.get("target_width") or body.get("width", 832)),
            "height": int(res.get("target_height") or body.get("height", 1152)),
            "seed": used_seed,
            "enable_hr": True,
            "hr_scale": float(body.get("hr_scale", 1.5)),
            "hr_upscaler": body.get("hr_upscaler") or "Latent",
            "hr_second_pass_steps": int(body.get("hr_second_pass_steps", 0)),
            "denoising_strength": float(body.get("denoising_strength", 0.35)),
            "hr_cfg": float(body.get("hr_cfg") or 0),
        }
        saved = gallery_store.save_item(
            image_bytes=img_bytes,
            recipe=recipe,
            engine="native",
            label="Hires Fix",
            parameters_text=infotexts[i] if i < len(infotexts) else "",
        )
        gallery_entries.append(
            {
                "id": saved["id"],
                "filename": saved["filename"],
                "url": saved["url"],
                "thumb_url": saved.get("thumb_url") or f"/api/gallery/thumb/{saved['filename']}",
                "width": saved["width"],
                "height": saved["height"],
                "seed": used_seed,
            }
        )

    parsed_info = {
        "seed": used_seed,
        "all_seeds": [used_seed],
        "infotexts": infotexts,
        "engine": "native",
        "notes": res.get("notes") or [],
    }
    return {
        "images": images,
        "info": json.dumps(parsed_info),
        "parsed_info": parsed_info,
        "gallery": gallery_entries,
        "target_width": res.get("target_width"),
        "target_height": res.get("target_height"),
        "engine": "native",
    }


def _snapshot_progress() -> dict[str, Any]:
    prog = native_engine.get_progress()
    return {
        **prog,
        "progress": round(float(prog.get("percent", 0.0)) / 100.0, 4),
        "state": {
            "sampling_step": prog.get("current_step", 0),
            "sampling_steps": prog.get("total_steps", 0),
            "job": prog.get("phase", ""),
        },
        "current_image": prog.get("preview"),
    }


class NativeGenerationJobManager:
    """Tracks background txt2img / hires_fix jobs for fast non-blocking polling."""

    def __init__(self, max_retained: int = 8) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._max_retained = max(2, int(max_retained))

    def _has_active_job_locked(self) -> bool:
        return any(j.get("status") in ("queued", "running") for j in self._jobs.values())

    def has_active_job(self) -> bool:
        with self._lock:
            return self._has_active_job_locked()

    def start_txt2img(self, payload: dict[str, Any]) -> dict[str, Any]:
        ov = payload.get("override_settings") or {}
        ckpt = str(payload.get("checkpoint") or ov.get("sd_model_checkpoint") or "")
        mods = [str(m) for m in (payload.get("modules") or ov.get("forge_additional_modules") or []) if m]
        vae = str(payload.get("vae") or ov.get("sd_vae") or "")
        if vae and vae.lower() not in ("automatic", "none") and vae not in mods:
            mods.insert(0, vae)
        record_generate_active_state(checkpoint=ckpt or None, modules=mods)

        job_id = uuid.uuid4().hex[:12]
        now = time.time()
        gpu_coordinator.check_native_allowed("image generation")
        with self._lock:
            if self._has_active_job_locked():
                raise GpuBusyError("GPU busy: a Plinth Native generation job is already running.")
            job: dict[str, Any] = {
                "job_id": job_id,
                "kind": "txt2img",
                "status": "queued",
                "created_ts": now,
                "finished_ts": None,
                "result": None,
                "error": "",
                "status_code": 200,
                "cancelled": False,
                "message": "Queued generation…",
            }
            self._jobs[job_id] = job
            self._prune_locked()
            initial_view = self._public_view_locked(job, include_progress=False)

        t = threading.Thread(
            target=self._run_txt2img,
            args=(job_id, dict(payload), ckpt, vae, mods),
            name=f"plinth-gen-{job_id}",
            daemon=True,
        )
        t.start()
        return initial_view

    def start_hires_fix(self, body: dict[str, Any]) -> dict[str, Any]:
        if not body.get("image_b64"):
            raise ValueError("image_b64 is required for Hires Fix.")

        job_id = uuid.uuid4().hex[:12]
        now = time.time()
        gpu_coordinator.check_native_allowed("Hires Fix")
        with self._lock:
            if self._has_active_job_locked():
                raise GpuBusyError("GPU busy: a Plinth Native generation job is already running.")
            job: dict[str, Any] = {
                "job_id": job_id,
                "kind": "hires_fix",
                "status": "queued",
                "created_ts": now,
                "finished_ts": None,
                "result": None,
                "error": "",
                "status_code": 200,
                "cancelled": False,
                "message": "Queued Hires Fix…",
            }
            self._jobs[job_id] = job
            self._prune_locked()
            initial_view = self._public_view_locked(job, include_progress=False)

        t = threading.Thread(
            target=self._run_hires_fix,
            args=(job_id, dict(body)),
            name=f"plinth-hr-{job_id}",
            daemon=True,
        )
        t.start()
        return initial_view

    def _run_txt2img(
        self,
        job_id: str,
        payload: dict[str, Any],
        ckpt: str,
        vae: str,
        mods: list[str],
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("cancelled"):
                return
            job["status"] = "running"
            job["message"] = "Running generation…"

        try:
            res = native_engine.txt2img(payload)
            final_payload = build_txt2img_response(payload, res, ckpt=ckpt, vae=vae, mods=mods)
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["status"] = "completed"
                    job["result"] = final_payload
                    job["finished_ts"] = time.time()
                    job["message"] = "Completed"
        except InterruptedError as exc:
            self._mark_cancelled(job_id, str(exc) or "Generation cancelled.")
        except GpuBusyError as exc:
            self._mark_failed(job_id, str(exc), status_code=409)
        except FileNotFoundError as exc:
            self._mark_failed(job_id, str(exc), status_code=404)
        except Exception as exc:
            self._mark_failed(job_id, f"Plinth Native generation failed: {exc}", status_code=500)

    def _run_hires_fix(self, job_id: str, body: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("cancelled"):
                return
            job["status"] = "running"
            job["message"] = "Applying Hires Fix…"

        try:
            res = native_engine.hires_fix(body)
            final_payload = build_hires_fix_response(body, res)
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["status"] = "completed"
                    job["result"] = final_payload
                    job["finished_ts"] = time.time()
                    job["message"] = "Completed"
        except InterruptedError as exc:
            self._mark_cancelled(job_id, str(exc) or "Hires Fix cancelled.")
        except GpuBusyError as exc:
            self._mark_failed(job_id, str(exc), status_code=409)
        except FileNotFoundError as exc:
            self._mark_failed(job_id, str(exc), status_code=404)
        except Exception as exc:
            self._mark_failed(job_id, f"Plinth Native Hires Fix failed: {exc}", status_code=500)

    def _mark_cancelled(self, job_id: str, message: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["status"] = "cancelled"
            job["cancelled"] = True
            job["message"] = message
            job["result"] = {
                "cancelled": True,
                "images": [],
                "info": "{}",
                "parsed_info": {"cancelled": True, "engine": "native"},
                "gallery": [],
                "engine": "native",
                "message": message,
            }
            job["finished_ts"] = time.time()

    def _mark_failed(self, job_id: str, error: str, *, status_code: int = 500) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job.get("cancelled"):
                return
            job["status"] = "failed"
            job["error"] = error
            job["status_code"] = status_code
            job["message"] = error
            job["finished_ts"] = time.time()

    def _public_view_locked(self, job: dict[str, Any], *, include_progress: bool = True) -> dict[str, Any]:
        now_ts = job.get("finished_ts") or time.time()
        elapsed = max(0.0, round(now_ts - float(job.get("created_ts") or now_ts), 2))
        out: dict[str, Any] = {
            "job_id": job["job_id"],
            "kind": job["kind"],
            "status": job["status"],
            "elapsed_sec": elapsed,
            "cancelled": bool(job.get("cancelled", False)),
            "message": job.get("message", ""),
            "error": job.get("error", ""),
            "status_code": int(job.get("status_code", 200)),
        }
        if job["status"] in ("queued", "running") and include_progress:
            out["progress_info"] = _snapshot_progress()
        elif job["status"] in ("completed", "cancelled"):
            out["result"] = job.get("result")
        return out

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            return self._public_view_locked(job, include_progress=True)

    def cancel_job(self, job_id: str) -> Optional[dict[str, Any]]:
        should_interrupt = False
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            if job["status"] in ("queued", "running"):
                job["cancelled"] = True
                if job["status"] == "queued":
                    job["status"] = "cancelled"
                    job["message"] = "Generation cancelled."
                    job["finished_ts"] = time.time()
                else:
                    job["message"] = "Stopping generation…"
                    should_interrupt = True
            view = self._public_view_locked(job, include_progress=False)
        if should_interrupt:
            try:
                native_engine.interrupt()
            except Exception:
                pass
        return view

    def _prune_locked(self) -> None:
        if len(self._jobs) <= self._max_retained:
            return
        finished = sorted(
            (
                (j.get("finished_ts") or j.get("created_ts") or 0.0, jid)
                for jid, j in self._jobs.items()
                if j.get("status") not in ("queued", "running")
            )
        )
        while len(self._jobs) > self._max_retained and finished:
            _, oldest_id = finished.pop(0)
            self._jobs.pop(oldest_id, None)


generation_job_manager = NativeGenerationJobManager()
