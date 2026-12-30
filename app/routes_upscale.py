"""FastAPI routes for standalone Topaz-style photo upscaling."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from app.services.gpu_coordinator import GpuBusyError, gpu_coordinator
from app.services.upscale_jobs import FORMAT_MEDIA_TYPES, upscale_job_manager

router = APIRouter(tags=["upscale"])


@router.post("/api/upscale/jobs")
async def api_start_upscale_job(
    file: Optional[UploadFile] = File(default=None),
    source_path: str = Form(default=""),
    upscaler_model: str = Form(default="Lanczos"),
    scale: float = Form(default=2.0),
    detail_strength: float = Form(default=0.0),
    detail_checkpoint: str = Form(default="auto"),
    tile_size: int = Form(default=512),
    tile_overlap: int = Form(default=64),
    output_format: str = Form(default="png"),
    jpg_quality: int = Form(default=95),
) -> dict[str, Any]:
    try:
        gpu_coordinator.check_native_allowed("photo upscaling")
        if file is not None:
            image_bytes = await file.read()
            orig_name = file.filename or "photo.png"
        elif source_path.strip():
            image_bytes, orig_name = upscale_job_manager.resolve_existing_source(source_path)
        else:
            raise ValueError("Provide either an uploaded image file or an existing source_path.")

        job = upscale_job_manager.start_job(
            image_bytes=image_bytes,
            original_filename=orig_name,
            upscaler_model=upscaler_model,
            scale=scale,
            detail_strength=detail_strength,
            detail_checkpoint=detail_checkpoint,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            output_format=output_format,
            jpg_quality=jpg_quality,
        )
        return {"ok": True, "job": job}
    except GpuBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/upscale/jobs/{job_id}")
def api_get_upscale_job(job_id: str) -> dict[str, Any]:
    job = upscale_job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Upscale job not found.")
    return {"ok": True, "job": job}


@router.post("/api/upscale/jobs/{job_id}/cancel")
def api_cancel_upscale_job(job_id: str) -> dict[str, Any]:
    try:
        job = upscale_job_manager.cancel_job(job_id)
        return {"ok": True, "job": job}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/api/upscale/jobs/{job_id}/source")
def api_upscale_job_source(job_id: str) -> FileResponse:
    path = upscale_job_manager.get_file_path(job_id, "source")
    if not path:
        raise HTTPException(status_code=404, detail="Upscale source image not found.")
    return FileResponse(path=str(path), media_type="image/png")


@router.get("/api/upscale/jobs/{job_id}/result")
def api_upscale_job_result(job_id: str, download: int = Query(default=0)) -> FileResponse:
    job = upscale_job_manager.get_job(job_id)
    path = upscale_job_manager.get_file_path(job_id, "result")
    if not job or not path:
        raise HTTPException(status_code=404, detail="Upscale result not found.")
    fmt = str(job.get("output_format") or "png")
    media_type = FORMAT_MEDIA_TYPES.get(fmt, "image/png")
    if download:
        return FileResponse(
            path=str(path),
            media_type=media_type,
            filename=str(job.get("download_filename") or path.name),
        )
    return FileResponse(path=str(path), media_type=media_type)


@router.get("/api/upscale/jobs/{job_id}/download")
def api_upscale_job_download(job_id: str) -> FileResponse:
    job = upscale_job_manager.get_job(job_id)
    path = upscale_job_manager.get_file_path(job_id, "result")
    if not job or not path:
        raise HTTPException(status_code=404, detail="Upscale result not found.")
    fmt = str(job.get("output_format") or "png")
    media_type = FORMAT_MEDIA_TYPES.get(fmt, "image/png")
    return FileResponse(
        path=str(path),
        media_type=media_type,
        filename=str(job.get("download_filename") or path.name),
    )


@router.post("/api/upscale/jobs/{job_id}/save-gallery")
def api_upscale_job_save_gallery(job_id: str) -> dict[str, Any]:
    try:
        return upscale_job_manager.save_to_gallery(job_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
