"""FastAPI application for SDXL LoRA Studio."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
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
    CropSpec,
    BulkCaptionRequest,
    CaptionUpdateRequest,
    CivitaiKeyRequest,
    DownloadCheckpointRequest,
    GenerateCaptionsRequest,
    ProjectSetupRequest,
    SamplePromptsRequest,
    StartTrainingRequest,
    TrainingOverrides,
)
from app.services.captions import (
    apply_bulk_caption_edit,
    assemble_caption,
    caption_job_manager,
    write_caption_file,
)
from app.services.downloader import download_manager, list_local_models
from app.services.gpu import detect_gpu
from app.services.imaging import (
    analyze_image,
    apply_crop_and_save,
    export_dataset_zip,
    import_dataset_zip,
    snap_to_64,
)
from app.services.trainer import detect_kohya_environment, training_runner
from app.services.checkpoint_sanitizer import prepare_checkpoint_for_kohya
from app.services.training_plan import (
    DATASET_GUIDES,
    build_default_sample_prompts,
    calculate_training_plan,
    evaluate_dataset_readiness,
    generate_dataset_toml,
    generate_training_toml,
)
from app.state import project_store, session_secrets

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title=APP_TITLE, version=APP_VERSION)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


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


@app.post("/api/projects/{slug}/crop")
def api_apply_crops(slug: str, body: ApplyCropsRequest) -> dict[str, Any]:
    project = _require_project(slug)
    dirs = project_store.ensure_project_dirs(slug)
    images = project.get("images", [])
    if not images:
        raise HTTPException(status_code=400, detail="Upload images before cropping.")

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
        )

        img["crop"] = {"x": x, "y": y, "w": w, "h": h}
        img["target_width"] = result["width"]
        img["target_height"] = result["height"]
        img["upscale_warning"] = result["upscale_warning"]
        img["cropped"] = True
        img["cropped_filename"] = dest_name
        if result["upscale_warning"]:
            upscale_warnings += 1

        # Preserve existing caption if present
        if img.get("caption_raw"):
            write_caption_file(subset_dir, dest_name, img["caption_raw"])

    mixed = _has_mixed_orientations(images)
    project["cropped_dir"] = str(subset_dir)
    project["mixed_orientations"] = mixed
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
        "enable_bucket": plan["enable_bucket"],
        "upscale_warnings": upscale_warnings,
        "images": images,
        "plan": plan,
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
        )
        img["target_width"] = result["width"]
        img["target_height"] = result["height"]
        img["upscale_warning"] = result["upscale_warning"]
        if img.get("caption_raw"):
            write_caption_file(Path(cropped_dir), img["cropped_filename"], img["caption_raw"])
        project["mixed_orientations"] = _has_mixed_orientations(images)

    project["images"] = images
    project_store.save_project(slug, project)
    return {"ok": True, "image": img, "images": images}


@app.get("/api/projects/{slug}/dataset.zip")
def api_export_dataset_zip(slug: str) -> Response:
    project = _require_project(slug)
    subset_dir_str = project.get("cropped_dir")
    if not subset_dir_str or not Path(subset_dir_str).exists():
        raise HTTPException(status_code=400, detail="Apply crops first before downloading the dataset ZIP.")
    zip_bytes = export_dataset_zip(project, Path(subset_dir_str))
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{slug}_dataset.zip"'},
    )


@app.post("/api/projects/{slug}/import-zip")
async def api_import_dataset_zip(slug: str, file: UploadFile = File(...)) -> dict[str, Any]:
    project = _require_project(slug)
    dirs = project_store.ensure_project_dirs(slug)
    zip_bytes = await file.read()

    gpu = detect_gpu()
    prelim_plan = calculate_training_plan(project=project, image_count=20, gpu_info=gpu)
    subset_dir = project_store.get_cropped_subset_dir(
        slug, int(prelim_plan["repeats"]), project.get("trigger_word", "ohwx")
    )

    try:
        result = import_dataset_zip(zip_bytes, dirs["raw"], subset_dir)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid Dataset ZIP: {exc}") from exc

    images = list(project.get("images", [])) + result["images"]
    project["images"] = images
    project["cropped_dir"] = str(subset_dir)
    project["mixed_orientations"] = _has_mixed_orientations(images)
    project = project_store.save_project(slug, project)

    readiness = evaluate_dataset_readiness(project.get("training_goal", "person"), len(images))
    return {
        "ok": True,
        "imported_count": result["imported_count"],
        "captions_count": result["captions_count"],
        "images": images,
        "readiness": readiness,
    }


# ---------------------------------------------------------------------------
# Step 3: Local JoyCaption Beta One & Caption Review
# ---------------------------------------------------------------------------

@app.post("/api/projects/{slug}/captions/generate")
def api_generate_captions(slug: str, body: GenerateCaptionsRequest) -> dict[str, Any]:
    project = _require_project(slug)
    project["use_pony_score_tags"] = body.use_pony_score_tags
    project_store.save_project(slug, project)

    try:
        job = caption_job_manager.start_tagging(
            slug=slug,
            use_pony_score_tags=body.use_pony_score_tags,
            strip_goal_tags=body.strip_goal_tags,
            rating_default=body.rating_default,
            overwrite_existing=body.overwrite_existing,
            mock_mode=body.mock_mode,
        )
        return {"ok": True, "job": job}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/projects/{slug}/captions/status")
def api_captions_status(slug: str) -> dict[str, Any]:
    _require_project(slug)
    return caption_job_manager.get_status(slug)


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

    sample_prompts_path = dirs["config"] / "sample_prompts.txt"
    sample_prompts_path.write_text("\n".join(project["sample_prompts"]) + "\n", encoding="utf-8")

    dataset_toml_path = dirs["config"] / "dataset.toml"
    dataset_toml = generate_dataset_toml(project, Path(subset_dir_str), plan)
    dataset_toml_path.write_text(dataset_toml, encoding="utf-8")

    # Auto-sanitize checkpoints with incompatible ".wrapped." CLIP keys
    # (e.g. RealTastic) into <checkpoint_dir>/.kohya_cache/ before Kohya starts.
    startup_messages: list[str] = []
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

    try:
        status = training_runner.start_training(
            slug=slug,
            training_toml_path=training_toml_path,
            plan=plan,
            dry_run=body.dry_run,
            startup_messages=startup_messages,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "ok": True,
        "status": status,
        "plan": plan,
        "config_files": {
            "dataset_toml": str(dataset_toml_path),
            "training_toml": str(training_toml_path),
            "sample_prompts": str(sample_prompts_path),
        },
    }


@app.post("/api/projects/{slug}/training/stop")
def api_stop_training(slug: str) -> dict[str, Any]:
    _require_project(slug)
    status = training_runner.stop_training(slug)
    return {"ok": True, "status": status}


@app.get("/api/projects/{slug}/training/status")
def api_training_status(slug: str) -> dict[str, Any]:
    _require_project(slug)
    return training_runner.get_status(slug)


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
    target = dirs["output"] / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Epoch file not found.")
    return FileResponse(
        target,
        media_type="application/octet-stream",
        filename=safe_name,
    )
