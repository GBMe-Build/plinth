"""Background job manager for standalone Topaz-style photo upscaling."""

from __future__ import annotations

import io
import re
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

from app.config import get_paths
from app.services.gallery_store import gallery_store
from app.services.native_engine import native_engine


def _encode_png_with_parameters(img: Image.Image, parameters_text: str) -> bytes:
    buf = io.BytesIO()
    meta = PngInfo()
    if parameters_text:
        meta.add_text("parameters", parameters_text)
    img.convert("RGB").save(buf, format="PNG", pnginfo=meta)
    return buf.getvalue()

_JOB_ID_RE = re.compile(r"^[a-f0-9]{12,32}$")
_MAX_RETAINED_JOBS = 20

FORMAT_MEDIA_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "webp": "image/webp",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_stem(filename: str) -> str:
    stem = Path(filename or "photo").stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "photo"
    return stem[:80]


class UpscaleJobManager:
    """Runs standalone tiled upscale jobs asynchronously via native_engine."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_flags: dict[str, threading.Event] = {}

    def has_active_job(self) -> bool:
        with self._lock:
            return any(j.get("status") in ("queued", "running") for j in self._jobs.values())

    def _jobs_root(self) -> Path:
        d = get_paths()["root"] / "plinth" / "upscale_jobs"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _job_dir(self, job_id: str) -> Path:
        if not _JOB_ID_RE.match(job_id or ""):
            raise ValueError("Invalid upscale job id.")
        return self._jobs_root() / job_id

    def _prune_old_jobs(self) -> None:
        with self._lock:
            finished = [
                (j.get("created_ts", 0.0), jid)
                for jid, j in self._jobs.items()
                if j.get("status") in ("done", "canceled", "error")
            ]
            if len(finished) <= _MAX_RETAINED_JOBS:
                return
            finished.sort()
            to_drop = finished[: len(finished) - _MAX_RETAINED_JOBS]
            for _, jid in to_drop:
                self._jobs.pop(jid, None)
                self._cancel_flags.pop(jid, None)
                jdir = self._jobs_root() / jid
                if jdir.is_dir():
                    shutil.rmtree(jdir, ignore_errors=True)

    def resolve_existing_source(self, source_path: str) -> tuple[bytes, str]:
        """Safely read an existing image from Plinth's gallery or a previous upscale job."""
        raw = (source_path or "").strip()
        if not raw:
            raise ValueError("Source image path is empty.")

        # Support /api/gallery/file/<filename>
        if raw.startswith("/api/gallery/file/"):
            fname = raw.split("/api/gallery/file/", 1)[1].split("?", 1)[0]
            if not fname or "/" in fname or "\\" in fname or ".." in fname:
                raise ValueError("Invalid gallery filename.")
            gdir = get_paths()["gallery"].resolve()
            target = (gdir / fname).resolve()
            if target.parent != gdir or not target.is_file():
                raise FileNotFoundError(f"Gallery image not found: {fname}")
            return target.read_bytes(), target.name

        # Support /api/upscale/jobs/<job_id>/result
        m_up = re.match(r"^/api/upscale/jobs/([a-f0-9]{12,32})/(result|source)(?:\?.*)?$", raw)
        if m_up:
            jid, kind = m_up.group(1), m_up.group(2)
            p = self.get_file_path(jid, kind)
            if not p or not p.is_file():
                raise FileNotFoundError("Referenced upscale image not found.")
            return p.read_bytes(), p.name

        # Support direct file path strictly inside gallery or upscale_jobs
        cand = Path(raw).resolve()
        allowed_roots = [get_paths()["gallery"].resolve(), self._jobs_root().resolve()]
        if any(root == cand.parent or root in cand.parents for root in allowed_roots):
            if cand.is_file():
                return cand.read_bytes(), cand.name
        raise ValueError("Source path is not within an allowed Plinth image directory.")

    def start_job(
        self,
        *,
        image_bytes: bytes,
        original_filename: str = "photo.png",
        upscaler_model: str = "Lanczos",
        scale: float = 2.0,
        detail_strength: float = 0.0,
        detail_checkpoint: str = "auto",
        tile_size: int = 512,
        tile_overlap: int = 64,
        output_format: str = "png",
        jpg_quality: int = 95,
    ) -> dict[str, Any]:
        if not image_bytes:
            raise ValueError("Image data is empty.")

        scale = float(scale)
        if not (1.0 <= scale <= 4.0):
            raise ValueError("Scale must be between 1.0 and 4.0.")
        detail_strength = float(detail_strength)
        if not (0.0 <= detail_strength <= 0.6):
            raise ValueError("Detail strength must be between 0.0 and 0.6.")
        tile_size = max(128, min(2048, int(tile_size or 512)))
        tile_overlap = max(0, min(tile_size // 2 - 1, int(tile_overlap or 64)))
        fmt = (output_format or "png").strip().lower()
        if fmt == "jpeg":
            fmt = "jpg"
        if fmt not in FORMAT_MEDIA_TYPES:
            raise ValueError("Output format must be png, jpg, or webp.")
        jpg_quality = max(50, min(100, int(jpg_quality or 95)))

        # Validate image, apply EXIF orientation transpose, and inspect dimensions
        try:
            with Image.open(io.BytesIO(image_bytes)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                src_w, src_h = rgb.size
        except Exception as exc:
            raise ValueError(f"Unsupported or unreadable image file: {exc}") from exc

        job_id = uuid.uuid4().hex[:16]
        jdir = self._job_dir(job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        src_path = jdir / "source.png"
        rgb.save(src_path, format="PNG")

        stem = _sanitize_stem(original_filename)
        scale_tag = f"{scale:.1f}".rstrip("0").rstrip(".")
        download_name = f"{stem}_{scale_tag}x.{fmt}"
        out_path = jdir / f"result.{fmt}"

        now_ts = time.time()
        job: dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "stage": "preparing",
            "progress": 0.0,
            "tile_current": 0,
            "tile_total": 0,
            "message": "Preparing…",
            "created_at": _now_iso(),
            "created_ts": now_ts,
            "finished_ts": None,
            "elapsed_sec": 0.0,
            "original_filename": original_filename or "photo.png",
            "download_filename": download_name,
            "source_width": src_w,
            "source_height": src_h,
            "output_width": max(1, int(round(src_w * scale))),
            "output_height": max(1, int(round(src_h * scale))),
            "upscaler_model": (upscaler_model or "Lanczos").strip(),
            "scale": scale,
            "detail_strength": detail_strength,
            "detail_checkpoint": (detail_checkpoint or "auto").strip(),
            "tile_size": tile_size,
            "tile_overlap": tile_overlap,
            "output_format": fmt,
            "jpg_quality": jpg_quality,
            "source_path": str(src_path),
            "output_path": str(out_path),
            "source_url": f"/api/upscale/jobs/{job_id}/source",
            "result_url": "",
            "download_url": "",
            "saved_to_gallery": False,
            "gallery_item_id": "",
            "parameters_text": "",
            "warning": "",
            "error": "",
            "diagnostics": {},
        }
        cancel_ev = threading.Event()
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_flags[job_id] = cancel_ev

        t = threading.Thread(target=self._run_job, args=(job_id,), daemon=True)
        t.start()
        self._prune_old_jobs()
        return self._public_view(job)

    def _public_view(self, job: dict[str, Any]) -> dict[str, Any]:
        now_ts = job.get("finished_ts") or time.time()
        elapsed = max(0.0, round(now_ts - float(job.get("created_ts") or now_ts), 2))
        out = {k: v for k, v in job.items() if k not in ("source_path", "output_path", "created_ts", "finished_ts")}
        out["elapsed_sec"] = elapsed
        return out

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            return self._public_view(job)

    def get_file_path(self, job_id: str, kind: str) -> Optional[Path]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            key = "source_path" if kind == "source" else "output_path"
            p = Path(str(job.get(key) or ""))
            return p if p.is_file() else None

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise FileNotFoundError("Upscale job not found.")
            ev = self._cancel_flags.get(job_id)
            if ev:
                ev.set()
            if job.get("status") == "running":
                job["message"] = "Cancelling…"
        native_engine.interrupt()
        return self.get_job(job_id) or {"job_id": job_id, "status": "canceled"}

    def save_to_gallery(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise FileNotFoundError("Upscale job not found.")
            if job.get("status") != "done":
                raise ValueError("Only completed upscale jobs can be saved to Gallery.")
            out_path = Path(str(job["output_path"]))
            if not out_path.is_file():
                raise FileNotFoundError("Upscaled result file not found on disk.")
            params_text = str(job.get("parameters_text") or "")
            fmt = str(job.get("output_format") or "png")
            recipe = {
                "checkpoint": job.get("detail_checkpoint") or "",
                "prompt": f"Upscaled ({job.get('upscaler_model')}, {job.get('scale')}x)",
                "negative_prompt": "",
                "width": int(job.get("output_width") or 0),
                "height": int(job.get("output_height") or 0),
                "enable_hr": True,
                "hr_scale": float(job.get("scale") or 2.0),
                "hr_upscaler": str(job.get("upscaler_model") or ""),
                "denoising_strength": float(job.get("detail_strength") or 0.0),
                "seed": 0,
            }
            label = f"Upscaled {job.get('scale')}x ({job.get('upscaler_model')})"

        if fmt == "png":
            png_bytes = out_path.read_bytes()
        else:
            with Image.open(out_path) as im:
                png_bytes = _encode_png_with_parameters(im, params_text)

        saved = gallery_store.save_item(
            image_bytes=png_bytes,
            recipe=recipe,
            engine="native",
            label=label,
            parameters_text=params_text,
        )
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["saved_to_gallery"] = True
                self._jobs[job_id]["gallery_item_id"] = str(saved.get("id") or "")
        return {"ok": True, "item": saved, "job": self.get_job(job_id)}

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            cancel_ev = self._cancel_flags.get(job_id)
            if not job:
                return
            payload = {
                "image_path": job["source_path"],
                "output_path": job["output_path"],
                "upscaler_model": job["upscaler_model"],
                "scale": job["scale"],
                "detail_strength": job["detail_strength"],
                "detail_checkpoint": job["detail_checkpoint"],
                "tile_size": job["tile_size"],
                "tile_overlap": job["tile_overlap"],
                "output_format": job["output_format"],
                "jpg_quality": job["jpg_quality"],
            }

        def _on_progress(msg: dict[str, Any]) -> None:
            with self._lock:
                j = self._jobs.get(job_id)
                if not j or j.get("status") != "running":
                    return
                phase = str(msg.get("phase") or j.get("stage") or "upscaling")
                j["stage"] = phase
                j["progress"] = float(msg.get("percent", j.get("progress", 0.0)))
                j["tile_current"] = int(msg.get("current_step", j.get("tile_current", 0)))
                j["tile_total"] = int(msg.get("total_steps", j.get("tile_total", 0)))
                if msg.get("message"):
                    j["message"] = str(msg["message"])

        try:
            if cancel_ev and cancel_ev.is_set():
                raise InterruptedError("Upscaling cancelled by user.")
            res = native_engine.upscale(payload, progress_cb=_on_progress)
            with self._lock:
                j = self._jobs.get(job_id)
                if j is not None:
                    j["status"] = "done"
                    j["stage"] = "done"
                    j["progress"] = 100.0
                    j["message"] = "Done"
                    j["finished_ts"] = time.time()
                    j["output_width"] = int(res.get("output_width") or j["output_width"])
                    j["output_height"] = int(res.get("output_height") or j["output_height"])
                    j["detail_checkpoint"] = str(res.get("detail_checkpoint") or j.get("detail_checkpoint") or "")
                    j["parameters_text"] = str(res.get("parameters_text") or "")
                    j["warning"] = str(res.get("warning") or "")
                    diag = res.get("diagnostics")
                    if isinstance(diag, dict):
                        j["diagnostics"] = dict(diag)
                    j["result_url"] = f"/api/upscale/jobs/{job_id}/result"
                    j["download_url"] = f"/api/upscale/jobs/{job_id}/download"
        except InterruptedError:
            with self._lock:
                j = self._jobs.get(job_id)
                if j is not None:
                    j["status"] = "canceled"
                    j["stage"] = "canceled"
                    j["message"] = "Cancelled."
                    j["finished_ts"] = time.time()
        except Exception as exc:
            with self._lock:
                j = self._jobs.get(job_id)
                if j is not None:
                    j["status"] = "error"
                    j["stage"] = "error"
                    j["error"] = str(exc)
                    j["message"] = str(exc)
                    j["finished_ts"] = time.time()


upscale_job_manager = UpscaleJobManager()
