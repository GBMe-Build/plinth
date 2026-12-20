"""FastAPI application for Plinth (Generate · LoRA Trainer · PNG Info)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import time
from datetime import datetime
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from starlette.background import BackgroundTask
from fastapi.responses import FileResponse, HTMLResponse, Response as StarletteResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    APP_TITLE,
    APP_VERSION,
    DEFAULT_CHECKPOINT,
    RESOLUTION_PRESETS,
    SDXL_FP16_FIX_VAE,
    get_paths,
)
from app.models import (
    ApplyCropsRequest,
    CropOptionsRequest,
    CropSpec,
    ForgeOptionsRequest,
    ForgePngInfoRequest,
    BulkCaptionRequest,
    CaptionUpdateRequest,
    CivitaiKeyRequest,
    DownloadCheckpointRequest,
    CaptionModeRequest,
    GenerateCaptionsRequest,
    ProjectSetupRequest,
    SamplePromptsRequest,
    ClonePodDatasetRequest,
    SavePodDatasetRequest,
    StartTrainingRequest,
    TrainingEngineRequest,
    TrainingOverrides,
)
from app.services.captions import (
    apply_bulk_caption_edit,
    assemble_caption,
    caption_job_manager,
    ensure_trigger_prefix,
    write_caption_file,
)
from app.services.downloader import download_manager, list_local_models
from app.services.gpu import detect_gpu
from app.services.forge_proxy import (
    ForgeOfflineError,
    check_forge_status,
    forge_request,
    list_local_project_loras,
)
from app.services.imaging import (
    analyze_image,
    apply_crop_and_save,
    auto_match_image_orientations,
    export_dataset_zip,
    export_dataset_zip_to_file,
    import_dataset_zip,
    import_dataset_zip_file,
    peek_dataset_zip_metadata,
    snap_to_64,
)
from app.services.png_info import (
    extract_png_parameters,
    parse_a1111_parameters,
)
from app.services.trainer import detect_kohya_environment, training_runner
from app.services.native_trainer import native_trainer
from app.services.pod_datasets import (
    clone_pod_snapshot_to_project,
    delete_pod_snapshot,
    import_pod_snapshot_into_project,
    list_pod_snapshots,
    save_project_to_pod,
)
from app.routes_merge import record_generate_active_state, router as merge_router
from app.routes_models import router as models_router
from app.routes_native import router as native_router
from app.services.gallery_store import gallery_store
from app.services.gpu_coordinator import gpu_coordinator
from app.services.native_engine import native_engine
from app.services.native_prompt import extract_loras_and_clean_prompt
from app.services.model_manager import model_manager
from app.services.checkpoint_sanitizer import prepare_checkpoint_for_kohya
from app.services.training_plan import (
    DATASET_GUIDES,
    build_default_sample_prompts,
    upgrade_legacy_sample_prompts,
    calculate_training_plan,
    evaluate_dataset_readiness,
    generate_dataset_toml,
    generate_training_toml,
)
from app.state import project_store, session_secrets

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title=APP_TITLE, version=APP_VERSION)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(merge_router)
app.include_router(models_router)
app.include_router(native_router)

gpu_coordinator.register_live_checker("training", lambda: bool(training_runner.list_active() or native_trainer.list_active()))
gpu_coordinator.register_live_checker(
    "captioning",
    lambda: any(
        getattr(j, "get", lambda *_: None)("status") == "running"
        for j in getattr(caption_job_manager, "_jobs", {}).values()
    ),
)


def _require_project(slug: str) -> dict[str, Any]:
    project = project_store.load_project(slug)
    if not project:
        raise HTTPException(status_code=404, detail=f"Project '{slug}' not found.")
    return project


def _has_mixed_orientations(images: list[dict[str, Any]]) -> bool:
    orientations: set[str] = set()
    for img in images:
        w = int(img.get("target_width") or 0)
        h = int(img.get("target_height") or 0)
        if w > h:
            orientations.add("landscape")
        elif h > w:
            orientations.add("portrait")
        elif w > 0:
            orientations.add("square")
    return len(orientations) > 1


@app.get("/", response_class=HTMLResponse)
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    gpu = detect_gpu()
    return {
        "ok": True,
        "app": APP_TITLE,
        "version": APP_VERSION,
        "gpu": gpu,
        "kohya_env": detect_kohya_environment(),
        "has_civitai_key": session_secrets.has_civitai_key(),
        "defaults": {
            "checkpoint": DEFAULT_CHECKPOINT,
            "vae": SDXL_FP16_FIX_VAE,
            "resolution_presets": RESOLUTION_PRESETS,
            "dataset_guides": DATASET_GUIDES,
        },
    }


# ---------------------------------------------------------------------------
# Session-only Civitai API Key (in-memory only, NEVER persisted)
# ---------------------------------------------------------------------------

@app.post("/api/session/civitai-key")
def set_civitai_key(body: CivitaiKeyRequest) -> dict[str, Any]:
    session_secrets.set_civitai_key(body.api_key)
    return {"ok": True, "has_key": session_secrets.has_civitai_key()}


@app.delete("/api/session/civitai-key")
def clear_civitai_key() -> dict[str, Any]:
    session_secrets.clear_civitai_key()
    return {"ok": True, "has_key": False}


@app.get("/api/session/civitai-key/status")
def civitai_key_status() -> dict[str, Any]:
    return {"has_key": session_secrets.has_civitai_key()}


# ---------------------------------------------------------------------------
# Checkpoints & VAEs
# ---------------------------------------------------------------------------

@app.get("/api/models")
def api_list_models() -> dict[str, Any]:
    return {
        "checkpoints": list_local_models("checkpoints"),
        "vaes": list_local_models("vae"),
        "default_checkpoint": DEFAULT_CHECKPOINT,
        "sdxl_fp16_fix_vae": SDXL_FP16_FIX_VAE,
    }


@app.post("/api/models/download/checkpoint")
def api_download_checkpoint(body: DownloadCheckpointRequest) -> dict[str, Any]:
    try:
        job = download_manager.start_civitai_download(
            version_id=body.version_id,
            file_id=body.file_id,
            filename=body.filename,
        )
        return {"ok": True, "job": job}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/download/vae")
def api_download_vae() -> dict[str, Any]:
    job = download_manager.start_vae_download()
    return {"ok": True, "job": job}


@app.get("/api/downloads/{job_id}")
def api_download_status(job_id: str) -> dict[str, Any]:
    job = download_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Download job not found.")
    return job


# ---------------------------------------------------------------------------
# Projects
# ---------------------------------------------------------------------------

@app.get("/api/projects")
def api_list_projects() -> dict[str, Any]:
    return {"projects": project_store.list_projects()}


@app.post("/api/projects")
def api_create_or_update_project(body: ProjectSetupRequest) -> dict[str, Any]:
    data = body.model_dump()
    data["model_family"] = body.model_family.value
    data["training_goal"] = body.training_goal.value
    data["vae_mode"] = body.vae_mode.value
    data["target_width"] = snap_to_64(body.target_width)
    data["target_height"] = snap_to_64(body.target_height)

    if data["vae_mode"] == "sdxl_fp16_fix" and not data.get("vae_path"):
        data["vae_path"] = str(get_paths()["vae"] / SDXL_FP16_FIX_VAE["filename"])

    project = project_store.create_or_update_project(data)
    if not project.get("sample_prompts"):
        project["sample_prompts"] = build_default_sample_prompts(
            trigger_word=project["trigger_word"],
            model_family=project["model_family"],
            training_goal=project["training_goal"],
            focus_note=project.get("focus_note", ""),
            width=project["target_width"],
            height=project["target_height"],
            checkpoint_name=Path(project.get("base_model_path") or "").name,
        )
        project = project_store.save_project(project["slug"], project)

    gpu = detect_gpu()
    image_count = len(project.get("images", []))
    plan = calculate_training_plan(
        project=project,
        image_count=image_count,
        gpu_info=gpu,
        overrides=project.get("training_overrides"),
        mixed_orientations=_has_mixed_orientations(project.get("images", [])),
    )
    return {"ok": True, "project": project, "plan": plan}


@app.get("/api/projects/{slug}")
def api_get_project(slug: str) -> dict[str, Any]:
    project = _require_project(slug)
    gpu = detect_gpu()
    images = project.get("images", [])
    plan = calculate_training_plan(
        project=project,
        image_count=len(images),
        gpu_info=gpu,
        overrides=project.get("training_overrides"),
        mixed_orientations=_has_mixed_orientations(images),
    )
    readiness = evaluate_dataset_readiness(project.get("training_goal", "person"), len(images))
    return {"project": project, "plan": plan, "readiness": readiness}


# ---------------------------------------------------------------------------
# Step 2: Upload, Crop, Quality Checks, ZIP Export & Re-Import
# ---------------------------------------------------------------------------

@app.post("/api/projects/{slug}/images")
async def api_upload_images(slug: str, files: list[UploadFile] = File(...)) -> dict[str, Any]:
    project = _require_project(slug)
    dirs = project_store.ensure_project_dirs(slug)
    target_w = snap_to_64(project.get("target_width", 832))
    target_h = snap_to_64(project.get("target_height", 1152))

    images: list[dict[str, Any]] = list(project.get("images", []))
    existing_hashes: dict[str, int] = {}
    for img in images:
        if img.get("dhash"):
            try:
                existing_hashes[img["id"]] = int(img["dhash"], 16)
            except ValueError:
                pass

    added: list[dict[str, Any]] = []
    skipped: list[str] = []

    for uf in files:
        orig_name = Path(uf.filename or "upload.png").name
        suffix = Path(orig_name).suffix.lower()
        if suffix not in ALLOWED_IMAGE_EXTENSIONS:
            skipped.append(orig_name)
            continue

        img_id = uuid.uuid4().hex[:10]
        raw_name = f"{img_id}{suffix}"
        raw_path = dirs["raw"] / raw_name
        content = await uf.read()
        raw_path.write_bytes(content)

        try:
            record = analyze_image(
                image_path=raw_path,
                image_id=img_id,
                original_filename=orig_name,
                existing_hashes=existing_hashes,
                target_w=target_w,
                target_h=target_h,
            )
            existing_hashes[img_id] = int(record["dhash"], 16)
            images.append(record)
            added.append(record)
        except Exception:
            raw_path.unlink(missing_ok=True)
            skipped.append(orig_name)

    project["images"] = images
    project = project_store.save_project(slug, project)
    readiness = evaluate_dataset_readiness(project.get("training_goal", "person"), len(images))
    return {
        "ok": True,
        "added_count": len(added),
        "skipped": skipped,
        "images": images,
        "readiness": readiness,
    }


@app.delete("/api/projects/{slug}/images/{image_id}")
def api_delete_image(slug: str, image_id: str) -> dict[str, Any]:
    project = _require_project(slug)
    dirs = project_store.ensure_project_dirs(slug)
    remaining: list[dict[str, Any]] = []
    removed = False

    subset_dir = Path(project["cropped_dir"]) if project.get("cropped_dir") else None

    for img in project.get("images", []):
        if img.get("id") == image_id:
            removed = True
            if img.get("raw_filename"):
                (dirs["raw"] / img["raw_filename"]).unlink(missing_ok=True)
            if subset_dir and img.get("cropped_filename"):
                cfile = subset_dir / img["cropped_filename"]
                cfile.unlink(missing_ok=True)
                (subset_dir / f"{cfile.stem}.txt").unlink(missing_ok=True)
        else:
            remaining.append(img)

    if not removed:
        raise HTTPException(status_code=404, detail="Image not found.")

    project["images"] = remaining
    project = project_store.save_project(slug, project)
    readiness = evaluate_dataset_readiness(project.get("training_goal", "person"), len(remaining))
    return {"ok": True, "images": remaining, "readiness": readiness}


@app.get("/api/projects/{slug}/images/{image_id}/raw")
def api_get_raw_image(slug: str, image_id: str) -> FileResponse:
    project = _require_project(slug)
    dirs = project_store.ensure_project_dirs(slug)
    for img in project.get("images", []):
        if img.get("id") == image_id:
            p = dirs["raw"] / img["raw_filename"]
            if p.exists():
                return FileResponse(p)
    raise HTTPException(status_code=404, detail="Raw image not found.")


@app.get("/api/projects/{slug}/images/{image_id}/cropped")
def api_get_cropped_image(slug: str, image_id: str) -> FileResponse:
    project = _require_project(slug)
    subset_dir_str = project.get("cropped_dir")
    if not subset_dir_str:
        raise HTTPException(status_code=404, detail="No cropped images yet.")
    subset_dir = Path(subset_dir_str)
    for img in project.get("images", []):
        if img.get("id") == image_id and img.get("cropped_filename"):
            p = subset_dir / img["cropped_filename"]
            if p.exists():
                return FileResponse(p)
    raise HTTPException(status_code=404, detail="Cropped image not found.")


class CropJobManager:
    """Tracks live progress for Apply Crops background jobs per project."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def get_status(self, slug: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(slug)
            if not job:
                return {
                    "status": "idle",
                    "completed": 0,
                    "total": 0,
                    "percent": 0,
                    "current_filename": "",
                    "error": "",
                    "result": None,
                }
            return dict(job)

    def start(self, slug: str, body: ApplyCropsRequest) -> dict[str, Any]:
        project = _require_project(slug)
        images = project.get("images", [])
        if not images:
            raise HTTPException(status_code=400, detail="Upload images before cropping.")

        with self._lock:
            existing = self._jobs.get(slug)
            if existing and existing.get("status") == "running":
                return dict(existing)
            state: dict[str, Any] = {
                "status": "running",
                "completed": 0,
                "total": len(images),
                "percent": 0,
                "current_filename": images[0].get("original_filename", ""),
                "error": "",
                "result": None,
            }
            self._jobs[slug] = state

        def _worker() -> None:
            def _on_progress(done: int, total: int, filename: str) -> None:
                with self._lock:
                    job = self._jobs.get(slug)
                    if job:
                        job["completed"] = done
                        job["total"] = total
                        job["percent"] = int(round((done / max(1, total)) * 100))
                        job["current_filename"] = filename

            try:
                result = _run_apply_crops(slug, body, progress_cb=_on_progress)
                with self._lock:
                    job = self._jobs.get(slug)
                    if job:
                        job["status"] = "completed"
                        job["completed"] = job["total"]
                        job["percent"] = 100
                        job["current_filename"] = ""
                        job["result"] = result
            except Exception as exc:
                with self._lock:
                    job = self._jobs.get(slug)
                    if job:
                        job["status"] = "error"
                        job["error"] = str(exc)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return self.get_status(slug)


crop_job_manager = CropJobManager()


def _run_apply_crops(
    slug: str,
    body: ApplyCropsRequest,
    progress_cb: Optional[Any] = None,
) -> dict[str, Any]:
    project = _require_project(slug)
    dirs = project_store.ensure_project_dirs(slug)
    images = project.get("images", [])
    if not images:
        raise HTTPException(status_code=400, detail="Upload images before cropping.")

    keep_full_res = (
        bool(body.keep_full_resolution)
        if body.keep_full_resolution is not None
        else bool(project.get("keep_full_resolution", False))
    )
    project["keep_full_resolution"] = keep_full_res

    gpu = detect_gpu()
    prelim_plan = calculate_training_plan(project=project, image_count=len(images), gpu_info=gpu)
    repeats = int(prelim_plan["repeats"])
    subset_dir = project_store.get_cropped_subset_dir(slug, repeats, project.get("trigger_word", "ohwx"))

    # Clean older subset folders if repeat count or trigger changed
    for child in dirs["img"].iterdir():
        if child.is_dir() and child.resolve() != subset_dir.resolve():
            shutil.rmtree(child, ignore_errors=True)

    crops_by_id = {c.image_id: c for c in body.crops}
    ext = "jpg" if body.output_format == "jpeg" else "png"
    upscale_warnings = 0
    total = len(images)

    for idx, img in enumerate(images, start=1):
        img_id = img["id"]
        spec = crops_by_id.get(img_id)
        if spec:
            x, y, w, h = spec.x, spec.y, spec.w, spec.h
            tw, th = snap_to_64(spec.target_width), snap_to_64(spec.target_height)
        else:
            c = img.get("crop") or {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
            x, y, w, h = c["x"], c["y"], c["w"], c["h"]
            tw = snap_to_64(img.get("target_width", project.get("target_width", 832)))
            th = snap_to_64(img.get("target_height", project.get("target_height", 1152)))

        src_path = dirs["raw"] / img["raw_filename"]
        dest_name = f"{idx:03d}_{img_id}.{ext}"
        dest_path = subset_dir / dest_name

        result = apply_crop_and_save(
            src_path=src_path,
            dest_path=dest_path,
            x=x,
            y=y,
            w=w,
            h=h,
            target_w=tw,
            target_h=th,
            output_format=body.output_format,
            keep_full_resolution=keep_full_res,
        )

        img["crop"] = {"x": x, "y": y, "w": w, "h": h}
        img["target_width"] = tw if keep_full_res else result["width"]
        img["target_height"] = th if keep_full_res else result["height"]
        img["cropped_width"] = result["width"]
        img["cropped_height"] = result["height"]
        img["upscale_warning"] = result["upscale_warning"]
        img["cropped"] = True
        img["cropped_filename"] = dest_name
        if result["upscale_warning"]:
            upscale_warnings += 1

        # Preserve existing caption if present
        if img.get("caption_raw"):
            write_caption_file(subset_dir, dest_name, img["caption_raw"])

        if progress_cb:
            progress_cb(idx, total, img.get("original_filename", dest_name))

    mixed = _has_mixed_orientations(images)
    project["cropped_dir"] = str(subset_dir)
    project["mixed_orientations"] = mixed
    project["keep_full_resolution"] = keep_full_res
    project["images"] = images
    project = project_store.save_project(slug, project)

    plan = calculate_training_plan(
        project=project,
        image_count=len(images),
        gpu_info=gpu,
        overrides=project.get("training_overrides"),
        mixed_orientations=mixed,
    )

    return {
        "ok": True,
        "cropped_count": len(images),
        "cropped_dir": str(subset_dir),
        "mixed_orientations": mixed,
        "keep_full_resolution": keep_full_res,
        "enable_bucket": plan["enable_bucket"],
        "upscale_warnings": upscale_warnings,
        "images": images,
        "plan": plan,
    }


@app.post("/api/projects/{slug}/crop")
def api_apply_crops(slug: str, body: ApplyCropsRequest) -> dict[str, Any]:
    return _run_apply_crops(slug, body)


@app.post("/api/projects/{slug}/crop/start")
def api_start_apply_crops(slug: str, body: ApplyCropsRequest) -> dict[str, Any]:
    return crop_job_manager.start(slug, body)


@app.get("/api/projects/{slug}/crop/progress")
def api_crop_progress(slug: str) -> dict[str, Any]:
    _require_project(slug)
    return crop_job_manager.get_status(slug)


@app.put("/api/projects/{slug}/crop/options")
def api_update_crop_options(slug: str, body: CropOptionsRequest) -> dict[str, Any]:
    project = _require_project(slug)
    project["keep_full_resolution"] = bool(body.keep_full_resolution)
    project = project_store.save_project(slug, project)
    return {"ok": True, "keep_full_resolution": project["keep_full_resolution"]}


@app.post("/api/projects/{slug}/crop/auto-match-orientations")
def api_auto_match_orientations(slug: str) -> dict[str, Any]:
    project = _require_project(slug)
    images = project.get("images", [])
    updated = auto_match_image_orientations(images)
    mixed = _has_mixed_orientations(images)
    project["images"] = images
    project["mixed_orientations"] = mixed
    project = project_store.save_project(slug, project)
    return {
        "ok": True,
        "updated_count": updated,
        "mixed_orientations": mixed,
        "images": images,
    }


@app.put("/api/projects/{slug}/images/{image_id}/crop")
def api_save_single_crop(slug: str, image_id: str, spec: CropSpec) -> dict[str, Any]:
    """Persist one photo's crop (used by the cropper's Previous/Next navigation).

    Saves the crop box and target size for just this image. If crops have already
    been applied for the dataset, this image's cropped file is regenerated too.
    Other images are left untouched.
    """
    project = _require_project(slug)
    images = project.get("images", [])
    img = next((i for i in images if i.get("id") == image_id), None)
    if img is None:
        raise HTTPException(status_code=404, detail="Image not found.")

    x, y, w, h = spec.x, spec.y, spec.w, spec.h
    tw, th = snap_to_64(spec.target_width), snap_to_64(spec.target_height)
    img["crop"] = {"x": x, "y": y, "w": w, "h": h}
    img["target_width"] = tw
    img["target_height"] = th
    keep_full_res = bool(project.get("keep_full_resolution", False))

    cropped_dir = project.get("cropped_dir")
    if img.get("cropped") and img.get("cropped_filename") and cropped_dir and Path(cropped_dir).is_dir():
        dirs = project_store.ensure_project_dirs(slug)
        dest_path = Path(cropped_dir) / img["cropped_filename"]
        ext = dest_path.suffix.lower().lstrip(".")
        result = apply_crop_and_save(
            src_path=dirs["raw"] / img["raw_filename"],
            dest_path=dest_path,
            x=x,
            y=y,
            w=w,
            h=h,
            target_w=tw,
            target_h=th,
            output_format="jpeg" if ext in ("jpg", "jpeg") else "png",
            keep_full_resolution=keep_full_res,
        )
        img["target_width"] = tw if keep_full_res else result["width"]
        img["target_height"] = th if keep_full_res else result["height"]
        img["cropped_width"] = result["width"]
        img["cropped_height"] = result["height"]
        img["upscale_warning"] = result["upscale_warning"]
        if img.get("caption_raw"):
            write_caption_file(Path(cropped_dir), img["cropped_filename"], img["caption_raw"])
        project["mixed_orientations"] = _has_mixed_orientations(images)

    project["images"] = images
    project_store.save_project(slug, project)
    return {"ok": True, "image": img, "images": images}


def _unlink_silent(path_str: str) -> None:
    try:
        os.unlink(path_str)
    except OSError:
        pass


@app.get("/api/projects/{slug}/dataset.zip")
def api_export_dataset_zip(slug: str) -> FileResponse:
    project = _require_project(slug)
    subset_dir_str = project.get("cropped_dir")
    if not subset_dir_str or not Path(subset_dir_str).exists():
        raise HTTPException(status_code=400, detail="Apply crops first before downloading the dataset ZIP.")
    try:
        tmp_path, _manifest = export_dataset_zip_to_file(project, Path(subset_dir_str))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return FileResponse(
        path=tmp_path,
        media_type="application/zip",
        filename=f"{slug}_dataset.zip",
        background=BackgroundTask(_unlink_silent, str(tmp_path)),
    )


@app.post("/api/projects/{slug}/import-zip")
async def api_import_dataset_zip(
    slug: str,
    file: UploadFile = File(...),
    apply_project_settings: bool = Form(default=True),
) -> dict[str, Any]:
    import tempfile as _tempfile

    project = _require_project(slug)
    dirs = project_store.ensure_project_dirs(slug)

    fd, tmp_name = _tempfile.mkstemp(prefix="plinth_upload_", suffix=".zip")
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with tmp_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)

        meta = peek_dataset_zip_metadata(tmp_path)
        settings = meta.get("project_settings") or {}
        existing_images = list(project.get("images", []))

        if apply_project_settings and settings:
            for k in (
                "trigger_word",
                "model_family",
                "training_goal",
                "focus_note",
                "target_width",
                "target_height",
                "use_pony_score_tags",
                "tags_only_captions",
                "keep_full_resolution",
                "training_overrides",
                "sample_prompts",
                "vae_mode",
                "vae_path",
                "training_engine",
            ):
                if k in settings and settings[k] is not None:
                    project[k] = settings[k]

        existing_cropped = project.get("cropped_dir")
        if existing_images and existing_cropped and Path(existing_cropped).exists():
            subset_dir = Path(existing_cropped)
        else:
            img_count = max(1, int(meta.get("image_count") or 1))
            gpu = detect_gpu()
            prelim_plan = calculate_training_plan(
                project=project,
                image_count=img_count,
                gpu_info=gpu,
                overrides=project.get("training_overrides"),
            )
            subset_dir = project_store.get_cropped_subset_dir(
                slug, int(prelim_plan["repeats"]), project.get("trigger_word", "ohwx")
            )

        existing_names = {
            str(im.get("cropped_filename") or im.get("raw_filename") or "")
            for im in existing_images
        }
        result = import_dataset_zip_file(tmp_path, dirs["raw"], subset_dir, existing_filenames=existing_names)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid Dataset ZIP: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    images = existing_images + result["images"]
    project["images"] = images
    project["cropped_dir"] = str(subset_dir)
    if not existing_images:
        project["dataset_sha256"] = result.get("dataset_sha256", "")
    project["mixed_orientations"] = _has_mixed_orientations(images)
    project = project_store.save_project(slug, project)

    readiness = evaluate_dataset_readiness(project.get("training_goal", "person"), len(images))
    return {
        "ok": True,
        "imported_count": result["imported_count"],
        "captions_count": result["captions_count"],
        "dataset_sha256": result.get("dataset_sha256", ""),
        "verified": result.get("verified"),
        "project": project,
        "images": images,
        "readiness": readiness,
    }


# ---------------------------------------------------------------------------
# Local Pod Dataset Snapshots (/workspace/plinth/datasets/)
# ---------------------------------------------------------------------------

@app.get("/api/pod-datasets")
@app.get("/api/datasets/pod")
def api_list_pod_datasets() -> dict[str, Any]:
    return {"ok": True, "snapshots": list_pod_snapshots()}


@app.post("/api/projects/{slug}/save-to-pod")
@app.post("/api/projects/{slug}/export-pod")
def api_save_project_to_pod(slug: str, body: Optional[SavePodDatasetRequest] = None) -> dict[str, Any]:
    project = _require_project(slug)
    subset_dir_str = project.get("cropped_dir")
    if not subset_dir_str or not Path(subset_dir_str).exists():
        raise HTTPException(status_code=400, detail="Apply crops first before saving to pod.")
    req = body or SavePodDatasetRequest()
    try:
        snap = save_project_to_pod(
            project=project,
            subset_dir=Path(subset_dir_str),
            snapshot_name=req.snapshot_name,
            overwrite=req.overwrite,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "snapshot": snap}


@app.post("/api/pod-datasets/{snapshot_slug}/clone")
@app.post("/api/datasets/pod/{snapshot_slug}/clone-project")
def api_clone_pod_dataset(snapshot_slug: str, body: Optional[ClonePodDatasetRequest] = None) -> dict[str, Any]:
    req = body or ClonePodDatasetRequest()
    try:
        return clone_pod_snapshot_to_project(
            snapshot_slug=snapshot_slug,
            new_project_name=req.project_name,
            training_engine=req.training_engine,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/projects/{slug}/import-pod/{snapshot_slug}")
def api_import_pod_dataset(
    slug: str,
    snapshot_slug: str,
    apply_project_settings: bool = Query(default=True),
) -> dict[str, Any]:
    project = _require_project(slug)
    try:
        return import_pod_snapshot_into_project(
            snapshot_slug=snapshot_slug,
            project=project,
            apply_project_settings=apply_project_settings,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/pod-datasets/{snapshot_slug}")
@app.delete("/api/datasets/pod/{snapshot_slug}")
def api_delete_pod_dataset(snapshot_slug: str) -> dict[str, Any]:
    try:
        return delete_pod_snapshot(snapshot_slug)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Step 3: Local JoyCaption Beta One & Caption Review
# ---------------------------------------------------------------------------

@app.post("/api/projects/{slug}/captions/generate")
def api_generate_captions(slug: str, body: GenerateCaptionsRequest) -> dict[str, Any]:
    project = _require_project(slug)
    project["use_pony_score_tags"] = body.use_pony_score_tags
    if body.tags_only is not None:
        project["tags_only_captions"] = bool(body.tags_only)
    project_store.save_project(slug, project)

    gpu_coordinator.acquire_for_heavy_task("captioning", detail=slug)
    try:
        job = caption_job_manager.start_tagging(
            slug=slug,
            use_pony_score_tags=body.use_pony_score_tags,
            strip_goal_tags=body.strip_goal_tags,
            rating_default=body.rating_default,
            overwrite_existing=body.overwrite_existing,
            mock_mode=body.mock_mode,
            tags_only=bool(project.get("tags_only_captions", False)),
        )
        return {"ok": True, "job": job}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/projects/{slug}/captions/status")
def api_captions_status(slug: str) -> dict[str, Any]:
    _require_project(slug)
    return caption_job_manager.get_status(slug)


def rebuild_captions_for_mode(project: dict[str, Any], tags_only: bool) -> int:
    """Rebuild stored captions from each image's saved JoyCaption sentence + booru tags.

    Lets the user flip Tags-only on/off after captioning without re-running JoyCaption.
    Images without stored tags/sentence (e.g. imported ZIP captions or hand-written raw
    captions) are left untouched.
    """
    subset_dir = Path(project["cropped_dir"]) if project.get("cropped_dir") else None
    trigger = project.get("trigger_word", "ohwx")
    rebuilt = 0
    for img in project.get("images", []):
        if not img.get("cropped"):
            continue
        tags = list(img.get("caption_tags") or [])
        sentence = str(img.get("caption_sentence") or "")
        if not tags and not sentence:
            continue
        img["caption_raw"] = assemble_caption(
            trigger_word=trigger,
            model_family=project.get("model_family", "pony"),
            sentence=sentence,
            tags=tags,
            rating=img.get("caption_rating", "rating_safe"),
            use_pony_score_tags=bool(project.get("use_pony_score_tags", False)),
            tags_only=tags_only,
        )
        if subset_dir and img.get("cropped_filename"):
            write_caption_file(subset_dir, img["cropped_filename"], img["caption_raw"])
        rebuilt += 1
    return rebuilt


@app.put("/api/projects/{slug}/captions/mode")
def api_set_caption_mode(slug: str, body: CaptionModeRequest) -> dict[str, Any]:
    """Persist the Step 3 Tags-only toggle and optionally rebuild existing captions."""
    project = _require_project(slug)
    project["tags_only_captions"] = bool(body.tags_only)
    rebuilt = rebuild_captions_for_mode(project, bool(body.tags_only)) if body.rebuild else 0
    project_store.save_project(slug, project)
    return {
        "ok": True,
        "tags_only_captions": bool(body.tags_only),
        "rebuilt_count": rebuilt,
        "images": project.get("images", []),
    }


@app.put("/api/projects/{slug}/captions/{image_id}")
def api_update_caption(slug: str, image_id: str, body: CaptionUpdateRequest) -> dict[str, Any]:
    project = _require_project(slug)
    subset_dir = Path(project["cropped_dir"]) if project.get("cropped_dir") else None
    found = None

    for img in project.get("images", []):
        if img.get("id") == image_id:
            if body.raw_caption is not None:
                img["caption_raw"] = body.raw_caption.strip()
            else:
                if body.sentence is not None:
                    img["caption_sentence"] = body.sentence.strip()
                if body.tags is not None:
                    img["caption_tags"] = [t.strip() for t in body.tags if t.strip()]
                img["caption_raw"] = assemble_caption(
                    trigger_word=project.get("trigger_word", "ohwx"),
                    model_family=project.get("model_family", "pony"),
                    sentence=img.get("caption_sentence", ""),
                    tags=img.get("caption_tags", []),
                    rating=img.get("caption_rating", "rating_safe"),
                    use_pony_score_tags=bool(project.get("use_pony_score_tags", False)),
                    tags_only=bool(project.get("tags_only_captions", False)),
                )
            if subset_dir and img.get("cropped_filename"):
                write_caption_file(subset_dir, img["cropped_filename"], img["caption_raw"])
            found = img
            break

    if not found:
        raise HTTPException(status_code=404, detail="Image not found.")

    project_store.save_project(slug, project)
    return {"ok": True, "image": found}


@app.post("/api/projects/{slug}/captions/bulk")
def api_bulk_captions(slug: str, body: BulkCaptionRequest) -> dict[str, Any]:
    project = _require_project(slug)
    subset_dir = Path(project["cropped_dir"]) if project.get("cropped_dir") else None
    images = project.get("images", [])
    current_captions = [img.get("caption_raw", "") for img in images]
    updated_captions = apply_bulk_caption_edit(
        captions=current_captions,
        action=body.action,
        value=body.value,
        replace_with=body.replace_with,
    )

    for img, new_cap in zip(images, updated_captions):
        img["caption_raw"] = new_cap
        if body.action == "remove_tag":
            target_low = body.value.strip().lower()
            img["caption_tags"] = [t for t in img.get("caption_tags", []) if t.lower() != target_low]
        elif body.action == "append_tag":
            val = body.value.strip()
            if val and not any(t.lower() == val.lower() for t in img.get("caption_tags", [])):
                img.setdefault("caption_tags", []).append(val)
        if subset_dir and img.get("cropped_filename"):
            write_caption_file(subset_dir, img["cropped_filename"], new_cap)

    project["images"] = images
    project_store.save_project(slug, project)
    return {"ok": True, "updated_count": len(images), "images": images}


# ---------------------------------------------------------------------------
# Step 4: Training Plan, Kohya Runner, Samples & LoRA Downloads
# ---------------------------------------------------------------------------

@app.post("/api/projects/{slug}/training/plan")
def api_preview_training_plan(slug: str, overrides: Optional[TrainingOverrides] = None) -> dict[str, Any]:
    project = _require_project(slug)
    gpu = detect_gpu()
    override_dict = overrides.model_dump(exclude_none=True) if overrides else project.get("training_overrides", {})
    if overrides is not None:
        project["training_overrides"] = override_dict
        project_store.save_project(slug, project)

    images = project.get("images", [])
    plan = calculate_training_plan(
        project=project,
        image_count=len(images),
        gpu_info=gpu,
        overrides=override_dict,
        mixed_orientations=_has_mixed_orientations(images),
    )
    return {"ok": True, "plan": plan, "gpu": gpu}


@app.put("/api/projects/{slug}/sample-prompts")
def api_update_sample_prompts(slug: str, body: SamplePromptsRequest) -> dict[str, Any]:
    project = _require_project(slug)
    cleaned = [p.strip() for p in body.prompts if p.strip()]
    project["sample_prompts"] = cleaned
    project_store.save_project(slug, project)
    return {"ok": True, "prompts": cleaned}


@app.get("/api/projects/{slug}/sample-prompts/suggested")
def api_suggested_sample_prompts(slug: str) -> dict[str, Any]:
    """Plinth's auto-suggested per-epoch preview prompts for this project's goal / model family."""
    project = _require_project(slug)
    prompts = build_default_sample_prompts(
        trigger_word=project.get("trigger_word", "ohwx"),
        model_family=project.get("model_family", "pony"),
        training_goal=project.get("training_goal", "person"),
        focus_note=project.get("focus_note", ""),
        width=project.get("target_width", 832),
        height=project.get("target_height", 1152),
        checkpoint_name=Path(project.get("base_model_path") or "").name,
    )
    return {"ok": True, "prompts": prompts}


@app.post("/api/projects/{slug}/training/start")
def api_start_training(slug: str, body: StartTrainingRequest) -> dict[str, Any]:
    project = _require_project(slug)
    dirs = project_store.ensure_project_dirs(slug)
    images = project.get("images", [])
    subset_dir_str = project.get("cropped_dir")
    if not images or not subset_dir_str or not Path(subset_dir_str).exists():
        raise HTTPException(status_code=400, detail="Please upload and crop images before starting training.")

    override_dict = (
        body.overrides.model_dump(exclude_none=True)
        if body.overrides
        else project.get("training_overrides", {})
    )
    if body.overrides is not None:
        project["training_overrides"] = override_dict

    if body.sample_prompts is not None:
        project["sample_prompts"] = [p.strip() for p in body.sample_prompts if p.strip()]
    elif not project.get("sample_prompts"):
        project["sample_prompts"] = build_default_sample_prompts(
            trigger_word=project.get("trigger_word", "ohwx"),
            model_family=project.get("model_family", "pony"),
            training_goal=project.get("training_goal", "person"),
            focus_note=project.get("focus_note", ""),
            width=project.get("target_width", 832),
            height=project.get("target_height", 1152),
            checkpoint_name=Path(project.get("base_model_path") or "").name,
        )

    project_store.save_project(slug, project)

    gpu = detect_gpu()
    plan = calculate_training_plan(
        project=project,
        image_count=len(images),
        gpu_info=gpu,
        overrides=override_dict,
        mixed_orientations=_has_mixed_orientations(images),
    )

    # Older projects saved preview prompts without Pony score tags; add them for Pony checkpoints.
    project["sample_prompts"] = upgrade_legacy_sample_prompts(
        project["sample_prompts"],
        model_family=project.get("model_family", "pony"),
        checkpoint_name=Path(project.get("base_model_path") or "").name,
    )
    project_store.save_project(slug, project)

    # Make sure every caption starts with "<trigger>, " so keep_tokens = 1 protects only the
    # trigger (older Pony captions could have score tags ahead of it).
    trigger_word = project.get("trigger_word", "ohwx")
    normalized_count = 0
    for img in images:
        raw_cap = img.get("caption_raw")
        if not raw_cap:
            continue
        fixed_cap = ensure_trigger_prefix(raw_cap, trigger_word)
        if fixed_cap != raw_cap:
            img["caption_raw"] = fixed_cap
            normalized_count += 1
        if img.get("cropped_filename"):
            write_caption_file(Path(subset_dir_str), img["cropped_filename"], img["caption_raw"])
    if normalized_count:
        startup_caption_note = f"[Plinth] Moved the trigger word to the front of {normalized_count} caption(s)."
    else:
        startup_caption_note = ""

    sample_prompts_path = dirs["config"] / "sample_prompts.txt"
    sample_prompts_path.write_text("\n".join(project["sample_prompts"]) + "\n", encoding="utf-8")

    dataset_toml_path = dirs["config"] / "dataset.toml"
    dataset_toml = generate_dataset_toml(project, Path(subset_dir_str), plan)
    dataset_toml_path.write_text(dataset_toml, encoding="utf-8")

    # Auto-sanitize checkpoints with incompatible ".wrapped." CLIP keys
    # (e.g. RealTastic) into <checkpoint_dir>/.kohya_cache/ before Kohya starts.
    startup_messages: list[str] = []
    if startup_caption_note:
        startup_messages.append(startup_caption_note)
    base_model_path = (project.get("base_model_path") or "").strip()
    kohya_model_path = base_model_path
    if base_model_path:
        kohya_model_path = str(
            prepare_checkpoint_for_kohya(base_model_path, log=startup_messages.append)
        )

    training_toml_path = dirs["config"] / "training_config.toml"
    training_toml = generate_training_toml(
        project=project,
        plan=plan,
        dataset_toml_path=dataset_toml_path,
        output_dir=dirs["output"],
        sample_prompts_path=sample_prompts_path if project["sample_prompts"] else None,
        pretrained_model_override=kohya_model_path or None,
    )
    training_toml_path.write_text(training_toml, encoding="utf-8")

    selected_engine = body.training_engine or project.get("training_engine") or "kohya"
    if project.get("training_engine") != selected_engine:
        project["training_engine"] = selected_engine
        project_store.save_project(slug, project)

    # Single-GPU safety: never run Kohya and Plinth Native simultaneously
    if training_runner.list_active() or native_trainer.list_active():
        raise HTTPException(
            status_code=409,
            detail="Another training run is already active on the GPU. Stop it or wait for it to finish first.",
        )

    gpu_coordinator.acquire_for_heavy_task("training", detail=f"{slug} ({selected_engine})")
    try:
        if selected_engine == "native":
            status = native_trainer.start_training(
                slug=slug,
                project=project,
                subset_dir=Path(subset_dir_str),
                plan=plan,
                overrides=override_dict,
                dry_run=body.dry_run,
                startup_messages=startup_messages,
            )
        else:
            status = training_runner.start_training(
                slug=slug,
                training_toml_path=training_toml_path,
                plan=plan,
                dry_run=body.dry_run,
                startup_messages=startup_messages,
            )
    except RuntimeError as exc:
        gpu_coordinator.release_heavy_task("training")
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "ok": True,
        "engine": selected_engine,
        "status": status,
        "plan": plan,
        "config_files": {
            "dataset_toml": str(dataset_toml_path),
            "training_toml": str(training_toml_path),
            "sample_prompts": str(sample_prompts_path),
        },
    }


@app.put("/api/projects/{slug}/training/engine")
def api_set_training_engine(slug: str, body: TrainingEngineRequest) -> dict[str, Any]:
    project = _require_project(slug)
    project["training_engine"] = body.training_engine
    project = project_store.save_project(slug, project)
    return {"ok": True, "training_engine": project["training_engine"]}


@app.post("/api/projects/{slug}/training/stop")
def api_stop_training(slug: str) -> dict[str, Any]:
    project = _require_project(slug)
    if any(a["slug"] == slug for a in native_trainer.list_active()):
        status = native_trainer.stop_training(slug)
    elif any(a["slug"] == slug for a in training_runner.list_active()):
        status = training_runner.stop_training(slug)
    elif project.get("training_engine") == "native":
        status = native_trainer.stop_training(slug)
    else:
        status = training_runner.stop_training(slug)
    gpu_coordinator.release_heavy_task("training")
    return {"ok": True, "status": status}


@app.get("/api/training/active")
def api_active_training() -> dict[str, Any]:
    """List training runs that are currently running/stopping so the UI can reattach after reload."""
    active = training_runner.list_active() + native_trainer.list_active()
    for item in active:
        project = project_store.load_project(item["slug"]) or {}
        item["name"] = project.get("name") or item["slug"]
    return {"active": active, "running": bool(active)}


@app.get("/api/projects/{slug}/training/status")
def api_training_status(slug: str) -> dict[str, Any]:
    project = _require_project(slug)
    if any(a["slug"] == slug for a in native_trainer.list_active()):
        return native_trainer.get_status(slug)
    if any(a["slug"] == slug for a in training_runner.list_active()):
        return training_runner.get_status(slug)
    if project.get("training_engine") == "native" or native_trainer.has_state(slug):
        st = native_trainer.get_status(slug)
        if project.get("training_engine") == "native" or st.get("status") != "idle":
            return st
    st = training_runner.get_status(slug)
    st.setdefault("engine", "kohya")
    return st


@app.get("/api/projects/{slug}/samples/{filename}")
def api_get_sample_image(slug: str, filename: str) -> FileResponse:
    _require_project(slug)
    dirs = project_store.ensure_project_dirs(slug)
    safe_name = Path(filename).name
    target = dirs["samples"] / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(target)


@app.get("/api/projects/{slug}/epochs/{filename}")
def api_download_epoch(slug: str, filename: str) -> FileResponse:
    _require_project(slug)
    dirs = project_store.ensure_project_dirs(slug)
    safe_name = Path(filename).name
    if Path(safe_name).suffix.lower() not in {".safetensors", ".json"}:
        raise HTTPException(status_code=400, detail="Only .safetensors and .json files can be downloaded.")
    target = dirs["output"] / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Epoch file not found.")
    return FileResponse(
        target,
        media_type="application/octet-stream",
        filename=safe_name,
    )


# ---------------------------------------------------------------------------
# Forge Neo Overlay Proxy (/api/forge/...) & PNG Info
# ---------------------------------------------------------------------------

def _handle_forge_error(exc: ForgeOfflineError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=str(exc))


@app.get("/api/forge/status")
async def api_forge_status() -> dict[str, Any]:
    return await check_forge_status()


def _model_identity_keys(*values: Any) -> set[str]:
    """Lowercased basename + stem keys for matching Forge entries against local files."""
    keys: set[str] = set()
    for v in values:
        text = str(v or "").strip()
        if not text:
            continue
        base = Path(text.split(" [", 1)[0].replace("\\", "/")).name.lower()
        if base:
            keys.add(base)
            keys.add(Path(base).stem.lower())
    return keys


def _list_local_model_files(category: str, extensions: tuple[str, ...]) -> list[Path]:
    try:
        d = get_paths()[category]
    except Exception:
        return []
    if not d.exists():
        return []
    out: list[Path] = []
    for p in sorted(d.iterdir()):
        if p.name.startswith(".") or ".preview." in p.name.lower():
            continue
        if not (p.is_file() or p.is_symlink()):
            continue
        if p.suffix.lower() in extensions:
            out.append(p)
    return out


@app.get("/api/forge/sd-models")
async def api_forge_sd_models(refresh: bool = True) -> Any:
    """Return Forge checkpoints, rescanning first and always appending local checkpoint files.

    Newly downloaded/merged checkpoints in /workspace/models/checkpoints therefore appear
    in Generate immediately, even if Forge Neo's cached list has not picked them up yet.
    """
    if refresh:
        try:
            await forge_request("POST", "/sdapi/v1/refresh-checkpoints", timeout=15.0)
        except Exception:
            pass
    try:
        raw = await forge_request("GET", "/sdapi/v1/sd-models", timeout=15.0)
    except ForgeOfflineError as exc:
        raise _handle_forge_error(exc) from exc

    models: list[Any] = list(raw) if isinstance(raw, list) else []
    seen: set[str] = set()
    for item in models:
        if isinstance(item, dict):
            seen |= _model_identity_keys(item.get("title"), item.get("model_name"), item.get("filename"))

    for p in _list_local_model_files("checkpoints", (".safetensors", ".ckpt")):
        if p.name.lower() in seen or p.stem.lower() in seen:
            continue
        seen |= _model_identity_keys(p.name)
        models.append({"title": p.name, "model_name": p.stem, "filename": str(p), "source": "local"})
    return models


@app.get("/api/forge/loras")
async def api_forge_loras(refresh: bool = True) -> dict[str, Any]:
    """Return LoRAs from Forge Neo merged with locally trained Plinth project epochs.

    Asks Forge Neo to rescan its LoRA folders first (refresh=true, the default) so newly
    symlinked project epoch LoRAs in /workspace/models/loras/<slug>/ are discoverable.
    """
    forge_loras: list[dict[str, Any]] = []
    forge_online = True
    if refresh:
        try:
            await forge_request("POST", "/sdapi/v1/refresh-loras", timeout=20.0)
        except ForgeOfflineError:
            pass
    try:
        raw = await forge_request("GET", "/sdapi/v1/loras", timeout=15.0)
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    forge_loras.append(
                        {
                            "name": item.get("name") or item.get("alias") or "",
                            "alias": item.get("alias") or item.get("name") or "",
                            "path": item.get("path") or "",
                            "source": "forge",
                        }
                    )
    except ForgeOfflineError:
        forge_online = False

    local_loras = list_local_project_loras()
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()

    # Put project LoRAs first so trained epochs are easy to pick
    for item in local_loras:
        key = str(item.get("name", "")).lower()
        if key and key not in seen:
            seen.add(key)
            merged.append(item)

    sidecar_index = model_manager.get_lora_sidecar_index()

    for item in forge_loras:
        key = str(item.get("name", "")).lower()
        if key and key not in seen:
            seen.add(key)
            merged.append(item)

    # Also include local LoRAs in /workspace/models/loras that aren't yet in Forge's list
    seen_stems: set[str] = set()
    for info in sidecar_index.values():
        stem_key = info["stem"].lower()
        if stem_key in seen_stems:
            continue
        seen_stems.add(stem_key)
        if stem_key not in seen and info["filename"].lower() not in seen:
            seen.add(stem_key)
            merged.append(
                {
                    "name": info["stem"],
                    "alias": info["stem"],
                    "path": info["path"],
                    "source": "local",
                }
            )

    # Attach saved sidecar trigger_words & recommended_weight to matching LoRAs
    for item in merged:
        name_key = str(item.get("name", "")).lower()
        alias_key = str(item.get("alias", "")).lower()
        sc = sidecar_index.get(name_key) or sidecar_index.get(alias_key)
        if sc:
            if sc.get("trigger_words"):
                item["trigger_words"] = sc["trigger_words"]
            if sc.get("recommended_weight") is not None:
                item["recommended_weight"] = sc["recommended_weight"]
            if sc.get("base_model"):
                item["base_model"] = sc["base_model"]

    # Also include local .safetensors/.pt LoRAs that Forge (and the sidecar index) hasn't surfaced yet
    for p in _list_local_model_files("loras", (".safetensors", ".pt")):
        if p.stem.lower() in seen or p.name.lower() in seen:
            continue
        seen.add(p.stem.lower())
        merged.append({"name": p.stem, "alias": p.stem, "path": str(p), "source": "local"})

    return {
        "online": forge_online,
        "loras": merged,
    }


@app.get("/api/forge/project-epochs")
def api_forge_project_epochs() -> dict[str, Any]:
    """Return all Plinth projects that have saved LoRA epochs (for Quick Epoch Compare)."""
    projects_out: list[dict[str, Any]] = []
    for proj in project_store.list_projects():
        slug = proj.get("slug", "")
        out_dir = project_store.project_dir(slug) / "output"
        if not out_dir.exists():
            continue
        epochs = []
        for f in sorted(out_dir.glob("*.safetensors")):
            if f.is_file():
                epochs.append(
                    {
                        "filename": f.name,
                        "stem": f.stem,
                        "size_mb": round(f.stat().st_size / (1024 * 1024), 1),
                    }
                )
        if epochs:
            projects_out.append(
                {
                    "slug": slug,
                    "name": proj.get("name", slug),
                    "trigger_word": proj.get("trigger_word", ""),
                    "epochs": epochs,
                }
            )
    return {"projects": projects_out}


@app.get("/api/forge/samplers")
async def api_forge_samplers() -> Any:
    try:
        return await forge_request("GET", "/sdapi/v1/samplers", timeout=15.0)
    except ForgeOfflineError as exc:
        raise _handle_forge_error(exc) from exc


@app.get("/api/forge/schedulers")
async def api_forge_schedulers() -> Any:
    try:
        return await forge_request("GET", "/sdapi/v1/schedulers", timeout=15.0)
    except ForgeOfflineError as exc:
        raise _handle_forge_error(exc) from exc


@app.get("/api/forge/vaes")
async def api_forge_vaes(refresh: bool = False) -> dict[str, Any]:
    """List VAEs known to Forge Neo (/sdapi/v1/sd-vae), always offering Automatic and None."""
    vaes: list[dict[str, str]] = [
        {"model_name": "Automatic", "label": "Automatic"},
        {"model_name": "None", "label": "None"},
    ]
    online = True
    if refresh:
        try:
            await forge_request("POST", "/sdapi/v1/refresh-vae", timeout=20.0)
        except ForgeOfflineError:
            pass
    try:
        raw = await forge_request("GET", "/sdapi/v1/sd-vae", timeout=15.0)
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("model_name") or item.get("name") or "").strip()
                if name and name.lower() not in {"automatic", "none"}:
                    vaes.append({"model_name": name, "label": name, "file_name": str(item.get("filename") or "")})
    except ForgeOfflineError:
        online = False
    return {"online": online, "vaes": vaes}


@app.get("/api/forge/upscalers")
async def api_forge_upscalers() -> Any:
    try:
        return await forge_request("GET", "/sdapi/v1/upscalers", timeout=15.0)
    except ForgeOfflineError as exc:
        raise _handle_forge_error(exc) from exc


async def _release_native_vram_for_forge() -> None:
    """Unload Plinth Native to 0 MB VRAM before Forge Neo loads a model or generates."""
    try:
        native_running = bool(native_engine.get_status().get("running"))
        gpu_owner = gpu_coordinator.get_status().get("owner")
        if native_running or gpu_owner == "native":
            await asyncio.to_thread(native_engine.unload_and_stop)
    except Exception:
        pass


@app.get("/api/forge/options")
async def api_forge_get_options() -> Any:
    try:
        return await forge_request("GET", "/sdapi/v1/options", timeout=15.0)
    except ForgeOfflineError as exc:
        raise _handle_forge_error(exc) from exc


@app.post("/api/forge/options")
async def api_forge_set_options(body: ForgeOptionsRequest) -> Any:
    payload: dict[str, Any] = dict(body.extra)
    if body.sd_model_checkpoint is not None:
        await _release_native_vram_for_forge()
        payload["sd_model_checkpoint"] = body.sd_model_checkpoint
        record_generate_active_state(checkpoint=body.sd_model_checkpoint)
    try:
        res = await forge_request("POST", "/sdapi/v1/options", json_body=payload, timeout=120.0)
        return {"ok": True, "result": res}
    except ForgeOfflineError as exc:
        raise _handle_forge_error(exc) from exc


def _is_truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def normalize_txt2img_overrides(payload: dict[str, Any]) -> dict[str, Any]:
    """Clean Plinth Generate overrides before forwarding to Forge Neo txt2img.

    - clip_skip ("auto" | 1 | 2) -> override_settings.CLIP_stop_at_last_layers (dropped when auto)
    - override_settings.sd_vae "Automatic"/empty is dropped so Forge keeps its current VAE
    - override_settings_restore_afterwards defaults to true whenever overrides are sent
    - distilled_cfg_scale is only forwarded for Flux preset requests
    """
    body = dict(payload)
    overrides = dict(body.get("override_settings") or {})

    clip_skip = body.pop("clip_skip", None)
    if clip_skip is not None and str(clip_skip).strip().lower() not in ("", "auto", "automatic"):
        try:
            overrides["CLIP_stop_at_last_layers"] = int(clip_skip)
        except (TypeError, ValueError):
            pass
    if str(overrides.get("CLIP_stop_at_last_layers", "")).strip().lower() in ("", "auto", "automatic", "none"):
        overrides.pop("CLIP_stop_at_last_layers", None)

    vae = overrides.get("sd_vae")
    if vae is None or str(vae).strip() == "" or str(vae).strip().lower() == "automatic":
        overrides.pop("sd_vae", None)

    add_mods = overrides.get("forge_additional_modules")
    if isinstance(add_mods, str):
        add_mods = [add_mods] if add_mods.strip() else []
    if isinstance(add_mods, list):
        cleaned_mods = [str(m).strip() for m in add_mods if str(m).strip() and str(m).strip().lower() not in {"automatic", "none"}]
        if cleaned_mods:
            overrides["forge_additional_modules"] = cleaned_mods
        else:
            overrides.pop("forge_additional_modules", None)
    elif "forge_additional_modules" in overrides:
        overrides.pop("forge_additional_modules", None)

    # Forge Neo crashes in the Hires Fix pass ("'NoneType' object is not iterable") when
    # enable_hr is true and hr_additional_modules is missing/None. "Use same choices" keeps
    # the currently loaded VAE/TE modules for the hires pass ([] would unload them).
    if _is_truthy(body.get("enable_hr")):
        mods = body.get("hr_additional_modules")
        if isinstance(mods, str):
            mods = [mods] if mods.strip() else []
        if not isinstance(mods, list) or not [m for m in mods if str(m).strip()]:
            body["hr_additional_modules"] = ["Use same choices"]
        else:
            body["hr_additional_modules"] = [str(m) for m in mods]
    elif body.get("hr_additional_modules", "__missing__") is None:
        body.pop("hr_additional_modules", None)

    if "hr_upscaler" in body and (body["hr_upscaler"] is None or str(body["hr_upscaler"]).strip() == ""):
        body["hr_upscaler"] = "None"

    # Hires CFG: blank / 0 / invalid means "same as base CFG" in Forge, so don't forward it.
    if "hr_cfg" in body:
        try:
            hr_cfg_val = float(body["hr_cfg"]) if body["hr_cfg"] is not None and str(body["hr_cfg"]).strip() != "" else 0.0
        except (TypeError, ValueError):
            hr_cfg_val = 0.0
        if not _is_truthy(body.get("enable_hr")) or not (hr_cfg_val > 0):
            body.pop("hr_cfg", None)
        else:
            body["hr_cfg"] = hr_cfg_val

    # Forge: width/height only need to be multiples of 8 (latent grid), never force 64.
    for dim in ("width", "height"):
        if dim in body and body[dim] is not None:
            try:
                body[dim] = max(64, min(2048, round_to_8(float(body[dim]))))
            except (TypeError, ValueError):
                pass

    preset = str(body.pop("model_preset", "") or "").lower()
    if preset and preset != "flux":
        body.pop("distilled_cfg_scale", None)

    if overrides:
        body["override_settings"] = overrides
        body.setdefault("override_settings_restore_afterwards", True)
    else:
        body.pop("override_settings", None)
        body.pop("override_settings_restore_afterwards", None)
    return body


@app.post("/api/forge/txt2img")
async def api_forge_txt2img(payload: dict[str, Any] = Body(...)) -> Any:
    await _release_native_vram_for_forge()
    payload = normalize_txt2img_overrides(payload)
    ov = payload.get("override_settings") or {}
    active_mods = list(ov.get("forge_additional_modules") or [])
    if ov.get("sd_vae") and ov["sd_vae"] not in active_mods and str(ov["sd_vae"]).lower() not in {"automatic", "none"}:
        active_mods.insert(0, str(ov["sd_vae"]))
    record_generate_active_state(modules=active_mods)
    try:
        res = await forge_request("POST", "/sdapi/v1/txt2img", json_body=payload, timeout=300.0)
    except ForgeOfflineError as exc:
        raise _handle_forge_error(exc) from exc

    # Enrich response with parsed info/seeds for easy gallery & Hires Fix reuse
    info_obj: dict[str, Any] = {}
    raw_info = res.get("info") if isinstance(res, dict) else None
    if isinstance(raw_info, str):
        try:
            info_obj = json.loads(raw_info)
        except ValueError:
            info_obj = {}
    elif isinstance(raw_info, dict):
        info_obj = raw_info

    if isinstance(res, dict):
        res["parsed_info"] = info_obj
    saved_res = save_generated_images(res, seeds_fallback=payload.get("seed"), hires=bool(_is_truthy(payload.get("enable_hr"))))
    _record_forge_images_in_persistent_gallery(saved_res, payload, hires=bool(_is_truthy(payload.get("enable_hr"))))
    return saved_res


# ---------------------------------------------------------------------------
# Generated image gallery files (unique filenames so Save / Save As never collide)
# ---------------------------------------------------------------------------

GALLERY_FILENAME_RE = re.compile(r"^plinth_\d{8}-\d{6}_-?\d+(?:_hr)?_[a-z0-9]{4}\.png$")
GALLERY_MAX_AGE_SECONDS = 7 * 24 * 3600


def gallery_dir() -> Path:
    from app.config import get_workspace_root

    d = get_workspace_root() / "gallery"
    d.mkdir(parents=True, exist_ok=True)
    return d


def make_gallery_filename(seed: Any, hires: bool = False) -> str:
    try:
        seed_part = str(int(seed))
    except (TypeError, ValueError):
        seed_part = "0"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = "_hr" if hires else ""
    return f"plinth_{stamp}_{seed_part}{suffix}_{uuid.uuid4().hex[:4]}.png"


def _decode_image_b64(b64: str) -> bytes:
    if "," in b64 and b64.strip().startswith("data:"):
        b64 = b64.split(",", 1)[1]
    return base64.b64decode(b64)


def _prune_gallery(directory: Path) -> None:
    cutoff = time.time() - GALLERY_MAX_AGE_SECONDS
    try:
        for f in directory.glob("plinth_*.png"):
            if f.is_file() and f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
    except OSError:
        pass



def _record_forge_images_in_persistent_gallery(res: Any, payload: dict[str, Any], hires: bool = False) -> None:
    """Best-effort mirror of Forge Neo generated images into the persistent searchable GalleryStore."""
    if not isinstance(res, dict) or not isinstance(res.get("images"), list):
        return
    try:
        from app.routes_merge import get_recorded_generate_state

        info = res.get("parsed_info") or {}
        all_seeds = info.get("all_seeds") if isinstance(info.get("all_seeds"), list) else []
        infotexts = info.get("infotexts") if isinstance(info.get("infotexts"), list) else []
        clean_prompt, merged_loras = extract_loras_and_clean_prompt(str(payload.get("prompt") or ""))
        ov = payload.get("override_settings") or {}
        gen_state = get_recorded_generate_state()
        ckpt = str(ov.get("sd_model_checkpoint") or gen_state.get("checkpoint") or "")
        mods = list(ov.get("forge_additional_modules") or gen_state.get("modules") or [])
        vae = str(ov.get("sd_vae") or "")
        if vae.lower() in ("automatic", "none"):
            vae = ""

        for i, b64 in enumerate(res["images"]):
            raw = _decode_image_b64(b64 if isinstance(b64, str) else "")
            if not raw:
                continue
            used_seed = all_seeds[i] if i < len(all_seeds) else info.get("seed", payload.get("seed", 0))
            recipe = {
                "checkpoint": ckpt,
                "vae": vae,
                "modules": mods,
                "prompt": clean_prompt,
                "negative_prompt": str(payload.get("negative_prompt") or ""),
                "loras": merged_loras,
                "sampler_name": str(payload.get("sampler_name") or "Euler a"),
                "scheduler": str(payload.get("scheduler") or "Automatic"),
                "steps": int(payload.get("steps") or 28),
                "cfg_scale": float(payload.get("cfg_scale") or 6.5),
                "clip_skip": int(ov.get("CLIP_stop_at_last_layers") or 2),
                "width": int(payload.get("width") or 832),
                "height": int(payload.get("height") or 1152),
                "seed": int(used_seed) if str(used_seed).lstrip("-").isdigit() else 0,
                "enable_hr": bool(hires),
                "hr_scale": float(payload.get("hr_scale") or 1.5),
                "hr_upscaler": str(payload.get("hr_upscaler") or ""),
                "hr_second_pass_steps": int(payload.get("hr_second_pass_steps") or 0),
                "denoising_strength": float(payload.get("denoising_strength") or 0.35),
                "hr_cfg": float(payload.get("hr_cfg") or 0),
            }
            saved = gallery_store.save_item(
                image_bytes=raw,
                recipe=recipe,
                engine="forge",
                label="Hires Fix" if hires else "Generated",
                parameters_text=str(infotexts[i]) if i < len(infotexts) else "",
            )
            if isinstance(res.get("gallery"), list) and i < len(res["gallery"]):
                res["gallery"][i]["gallery_id"] = saved["id"]
    except Exception:
        pass

def save_generated_images(res: Any, seeds_fallback: Any = None, hires: bool = False) -> Any:
    """Persist each returned image under a unique filename and attach gallery metadata."""
    if not isinstance(res, dict) or not isinstance(res.get("images"), list):
        return res
    from PIL import Image

    info = res.get("parsed_info") or {}
    all_seeds = info.get("all_seeds") if isinstance(info.get("all_seeds"), list) else []
    directory = gallery_dir()
    _prune_gallery(directory)
    gallery: list[dict[str, Any]] = []
    for i, b64 in enumerate(res["images"]):
        entry: dict[str, Any] = {"index": i}
        try:
            raw = _decode_image_b64(b64 if isinstance(b64, str) else "")
            with Image.open(io.BytesIO(raw)) as im:
                width, height = im.size
                fmt = (im.format or "PNG").upper()
            seed = all_seeds[i] if i < len(all_seeds) else info.get("seed", seeds_fallback)
            filename = make_gallery_filename(seed, hires=hires)
            while (directory / filename).exists():
                filename = make_gallery_filename(seed, hires=hires)
            (directory / filename).write_bytes(raw)
            entry.update(
                {
                    "filename": filename,
                    "url": f"/api/forge/gallery/{filename}",
                    "width": width,
                    "height": height,
                    "format": fmt,
                    "seed": seed,
                }
            )
        except Exception:
            entry.update({"filename": None, "url": None})
        gallery.append(entry)
    res["gallery"] = gallery
    return res


@app.get("/api/forge/gallery/{filename}")
def api_forge_gallery_image(filename: str, download: bool = False) -> Any:
    """Serve a generated image from the gallery folder with its unique filename."""
    if not GALLERY_FILENAME_RE.match(filename):
        raise HTTPException(status_code=404, detail="Image not found.")
    path = gallery_dir() / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")
    disposition = "attachment" if download else "inline"
    return FileResponse(
        path,
        media_type="image/png",
        headers={
            "Content-Disposition": f'{disposition}; filename="{filename}"',
            "Cache-Control": "no-cache",
        },
    )


def _attach_parsed_info(res: Any) -> Any:
    """Enrich a Forge txt2img/img2img response with parsed info/seeds."""
    info_obj: dict[str, Any] = {}
    raw_info = res.get("info") if isinstance(res, dict) else None
    if isinstance(raw_info, str):
        try:
            info_obj = json.loads(raw_info)
        except ValueError:
            info_obj = {}
    elif isinstance(raw_info, dict):
        info_obj = raw_info
    if isinstance(res, dict):
        res["parsed_info"] = info_obj
    return res


def round_to_8(value: float) -> int:
    """Round to the nearest multiple of 8 (minimum 8), matching Forge's sRound."""
    import math

    return max(8, int(math.floor(float(value) / 8.0 + 0.5)) * 8)


def hires_target_size(width: int, height: int, scale: float) -> tuple[int, int]:
    return round_to_8(width * scale), round_to_8(height * scale)


_PIXEL_UPSCALE_SKIP = {"", "none", "latent"}


def build_post_hires_img2img_payload(body: dict[str, Any]) -> tuple[dict[str, Any], int, int]:
    """Build a Forge img2img request that refines an already-generated image at the hires target size.

    Only the hires steps are run (steps = hr_second_pass_steps), using the image's own
    prompt / negative / sampler / scheduler / cfg / seed / overrides.
    """
    image = body.get("image") or body.get("init_image")
    if not isinstance(image, str) or not image.strip():
        raise HTTPException(status_code=400, detail="Apply Hires Fix needs the generated image.")
    if "," in image and image.strip().startswith("data:"):
        image = image.split(",", 1)[1]

    params = dict(body.get("params") or {})
    try:
        src_w = int(body.get("width") or params.get("width") or 0)
        src_h = int(body.get("height") or params.get("height") or 0)
    except (TypeError, ValueError):
        src_w = src_h = 0
    if src_w <= 0 or src_h <= 0:
        raise HTTPException(status_code=400, detail="Apply Hires Fix needs the image's current width and height.")

    def _num(key_body: str, key_param: str, default: float) -> float:
        for src, key in ((body, key_body), (params, key_param)):
            val = src.get(key)
            if val is not None and str(val).strip() != "":
                try:
                    return float(val)
                except (TypeError, ValueError):
                    pass
        return default

    scale = _num("hr_scale", "hr_scale", 1.5)
    if scale <= 1.0:
        raise HTTPException(status_code=400, detail="Hires upscale factor must be greater than 1.0 to enlarge the image.")
    hr_steps = int(_num("hr_second_pass_steps", "hr_second_pass_steps", 12))
    if hr_steps <= 0:
        hr_steps = int(params.get("steps") or 12)
    denoise = _num("denoising_strength", "denoising_strength", 0.35)
    denoise = min(1.0, max(0.01, denoise))
    # Hires CFG (hr_cfg): use it for the refinement pass when > 0, else the image's base CFG.
    hr_cfg = _num("hr_cfg", "hr_cfg", 0.0)

    target_w, target_h = hires_target_size(src_w, src_h, scale)

    payload: dict[str, Any] = {
        "init_images": [image],
        "resize_mode": 0,
        "prompt": params.get("prompt", ""),
        "negative_prompt": params.get("negative_prompt", ""),
        "sampler_name": params.get("sampler_name") or "Euler a",
        "scheduler": params.get("scheduler") or "Automatic",
        "width": target_w,
        "height": target_h,
        "steps": max(1, hr_steps),
        "cfg_scale": hr_cfg if hr_cfg > 0 else params.get("cfg_scale", 6.5),
        "denoising_strength": denoise,
        "batch_size": 1,
        "n_iter": 1,
        "seed": body.get("seed", params.get("seed", -1)),
    }
    if params.get("distilled_cfg_scale") is not None:
        payload["distilled_cfg_scale"] = params["distilled_cfg_scale"]
    if params.get("override_settings"):
        payload["override_settings"] = dict(params["override_settings"])
        payload["override_settings_restore_afterwards"] = True
    payload = normalize_txt2img_overrides(payload)
    # img2img never uses hires fields
    for key in ("enable_hr", "hr_upscaler", "hr_scale", "hr_second_pass_steps", "hr_additional_modules", "hr_cfg"):
        payload.pop(key, None)
    return payload, target_w, target_h


async def _upscale_with_forge_upscaler(image_b64: str, upscaler: str, target_w: int, target_h: int) -> str:
    """Use Forge Extras to upscale with a named upscaler (e.g. 4x-UltraSharp) to the exact target size."""
    res = await forge_request(
        "POST",
        "/sdapi/v1/extra-single-image",
        json_body={
            "image": image_b64,
            "resize_mode": 1,
            "upscaling_resize_w": target_w,
            "upscaling_resize_h": target_h,
            "upscaler_1": upscaler,
            "upscaler_2": "None",
        },
        timeout=300.0,
    )
    out = res.get("image") if isinstance(res, dict) else None
    if not isinstance(out, str) or not out:
        raise ForgeOfflineError("Forge Neo did not return an upscaled image.", status_code=502)
    return out


@app.post("/api/forge/hires-fix")
async def api_forge_post_hires_fix(body: dict[str, Any] = Body(...)) -> Any:
    """Apply Hires Fix to an already generated image (img2img at the hires target size, hires steps only)."""
    await _release_native_vram_for_forge()
    payload, target_w, target_h = build_post_hires_img2img_payload(body)
    upscaler = str(body.get("hr_upscaler") or (body.get("params") or {}).get("hr_upscaler") or "None").strip()
    upscaled_first = False
    if upscaler.lower() not in _PIXEL_UPSCALE_SKIP and not upscaler.lower().startswith("latent"):
        try:
            payload["init_images"] = [await _upscale_with_forge_upscaler(payload["init_images"][0], upscaler, target_w, target_h)]
            upscaled_first = True
        except ForgeOfflineError as exc:
            if exc.status_code in (503, 504):
                raise _handle_forge_error(exc) from exc
            # Upscaler unavailable: fall back to img2img's own resize (Lanczos) to the target size.
            upscaled_first = False
    try:
        res = await forge_request("POST", "/sdapi/v1/img2img", json_body=payload, timeout=300.0)
    except ForgeOfflineError as exc:
        raise _handle_forge_error(exc) from exc
    res = _attach_parsed_info(res)
    res = save_generated_images(res, seeds_fallback=payload.get("seed"), hires=True)
    if isinstance(res, dict):
        res["hires_target"] = {"width": target_w, "height": target_h}
        res["hires_upscaler_used"] = upscaler if upscaled_first or upscaler.lower() in _PIXEL_UPSCALE_SKIP or upscaler.lower().startswith("latent") else "None"
    return res


@app.post("/api/forge/img2img")
async def api_forge_img2img(payload: dict[str, Any] = Body(...)) -> Any:
    await _release_native_vram_for_forge()
    payload = normalize_txt2img_overrides(payload)
    try:
        res = await forge_request("POST", "/sdapi/v1/img2img", json_body=payload, timeout=300.0)
    except ForgeOfflineError as exc:
        raise _handle_forge_error(exc) from exc
    return save_generated_images(_attach_parsed_info(res), seeds_fallback=payload.get("seed"))


@app.get("/api/forge/progress")
async def api_forge_progress() -> Any:
    try:
        return await forge_request("GET", "/sdapi/v1/progress?skip_current_image=false", timeout=10.0)
    except ForgeOfflineError as exc:
        raise _handle_forge_error(exc) from exc


@app.post("/api/forge/interrupt")
async def api_forge_interrupt() -> Any:
    try:
        res = await forge_request("POST", "/sdapi/v1/interrupt", timeout=10.0)
        return {"ok": True, "result": res}
    except ForgeOfflineError as exc:
        raise _handle_forge_error(exc) from exc


@app.post("/api/forge/png-info")
async def api_forge_png_info_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    """Parse A1111/Forge PNG metadata locally via Pillow, falling back to Forge API if needed."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    raw_params = extract_png_parameters(data)
    source = "local"

    if not raw_params:
        # Fallback to Forge Neo /sdapi/v1/png-info if online
        b64 = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
        try:
            forge_res = await forge_request(
                "POST", "/sdapi/v1/png-info", json_body={"image": b64}, timeout=15.0
            )
            if isinstance(forge_res, dict) and forge_res.get("info"):
                raw_params = str(forge_res["info"]).strip()
                source = "forge"
        except ForgeOfflineError:
            pass

    parsed = parse_a1111_parameters(raw_params)
    return {
        "ok": True,
        "source": source,
        "has_metadata": bool(raw_params),
        "raw_parameters": raw_params,
        "parsed": parsed,
    }


@app.post("/api/forge/png-info/base64")
async def api_forge_png_info_base64(body: ForgePngInfoRequest) -> dict[str, Any]:
    """Parse A1111/Forge PNG metadata from a base64 image string (works offline too)."""
    b64_str = body.image.strip()
    raw_b64 = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
    try:
        data = base64.b64decode(raw_b64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image data.") from exc

    raw_params = extract_png_parameters(data)
    source = "local"

    if not raw_params:
        try:
            forge_res = await forge_request(
                "POST", "/sdapi/v1/png-info", json_body={"image": b64_str}, timeout=15.0
            )
            if isinstance(forge_res, dict) and forge_res.get("info"):
                raw_params = str(forge_res["info"]).strip()
                source = "forge"
        except ForgeOfflineError:
            pass

    parsed = parse_a1111_parameters(raw_params)
    return {
        "ok": True,
        "source": source,
        "has_metadata": bool(raw_params),
        "raw_parameters": raw_params,
        "parsed": parsed,
    }
