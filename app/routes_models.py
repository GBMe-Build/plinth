"""FastAPI routes for Phase 2 — CivitAI Browser, Download Queue, and Local Model Manager."""

from __future__ import annotations

import mimetypes
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.services.civitai_browser import (
    CIVITAI_LEGAL_BLOCK_CODE,
    CIVITAI_LEGAL_BLOCK_MESSAGE,
    CivitaiApiError,
    civitai_browser,
    fetch_and_cache_thumbnail,
    parse_civitai_lookup,
)
from app.services.hf_browser import (
    HuggingFaceApiError,
    hf_browser,
)
from app.services.model_manager import (
    VALID_CATEGORIES,
    UploadConflictError,
    chunked_upload_manager,
    get_recommended_upscalers,
    model_manager,
    resolve_safe_model_path,
)

router = APIRouter(tags=["models"])


def _civitai_error_response(exc: CivitaiApiError) -> Any:
    """Map a CivitAI client error to an HTTP error.

    HTTP 451 returns a structured JSON body (plain-English message + stable error code)
    so the UI can render its calm "unavailable for legal/regional reasons" notice.
    """
    if exc.status_code == 451:
        return JSONResponse(
            status_code=451,
            content={
                "detail": CIVITAI_LEGAL_BLOCK_MESSAGE,
                "error_code": CIVITAI_LEGAL_BLOCK_CODE,
                "status_code": 451,
                "source": "civitai",
            },
        )
    return HTTPException(status_code=exc.status_code, detail=str(exc))


class StartModelDownloadRequest(BaseModel):
    version_id: Optional[str] = None
    file_id: Optional[str] = None
    download_url: Optional[str] = None
    filename: Optional[str] = None
    category: str = Field(default="checkpoints")
    expected_sha256: Optional[str] = None
    expected_size_bytes: int = 0
    model_name: str = ""
    version_name: str = ""
    civitai_model_id: Optional[int] = None
    civitai_url: str = ""
    base_model: str = ""
    trigger_words: list[str] = Field(default_factory=list)
    recommended_weight: Optional[float] = None
    preview_url: str = ""


class StartHuggingFaceDownloadRequest(BaseModel):
    url: Optional[str] = None
    repo_id: Optional[str] = None
    filename: Optional[str] = None
    revision: str = Field(default="main")
    category: str = Field(default="checkpoints")
    save_filename: Optional[str] = None
    model_name: str = ""
    expected_size_bytes: int = 0
    hf_token: Optional[str] = None


class UpdateModelMetadataRequest(BaseModel):
    trigger_words: Optional[list[str]] = None
    recommended_weight: Optional[float] = None
    clear_recommended_weight: bool = False
    notes: Optional[str] = None
    base_model: Optional[str] = None
    model_name: Optional[str] = None


# ----------------------------------------------------------------------
# CIVITAI BROWSE & LOOKUP
# ----------------------------------------------------------------------


@router.get("/api/civitai/search")
def api_civitai_search(
    query: str = "",
    types: Optional[str] = None,
    base_models: Optional[str] = None,
    sort: str = "Most Downloaded",
    period: str = "AllTime",
    nsfw: bool = False,
    limit: int = 20,
    page: Optional[int] = None,
    cursor: Optional[str] = None,
) -> dict[str, Any]:
    # If the user pasted a direct CivitAI URL or numeric ID into the search box, resolve it directly
    parsed = parse_civitai_lookup(query)
    if parsed:
        try:
            model = civitai_browser.lookup(query)
            return {
                "items": [model],
                "metadata": {"next_cursor": None, "next_page": None, "current_page": 1, "total_items": 1},
                "lookup_match": True,
                "has_civitai_key": bool(civitai_browser._build_headers().get("Authorization")),
            }
        except CivitaiApiError as exc:
            mapped = _civitai_error_response(exc)
            if isinstance(mapped, JSONResponse):
                return mapped
            raise mapped from exc

    type_list = [t.strip() for t in types.split(",") if t.strip()] if types else None
    base_list = [b.strip() for b in base_models.split(",") if b.strip()] if base_models else None
    try:
        return civitai_browser.search_models(
            query=query,
            types=type_list,
            base_models=base_list,
            sort=sort,
            period=period,
            nsfw=nsfw,
            limit=limit,
            page=page,
            cursor=cursor,
        )
    except CivitaiApiError as exc:
        mapped = _civitai_error_response(exc)
        if isinstance(mapped, JSONResponse):
            return mapped
        raise mapped from exc


@router.get("/api/civitai/lookup")
def api_civitai_lookup(q: str = Query(..., min_length=1)) -> dict[str, Any]:
    try:
        return civitai_browser.lookup(q)
    except CivitaiApiError as exc:
        mapped = _civitai_error_response(exc)
        if isinstance(mapped, JSONResponse):
            return mapped
        raise mapped from exc


@router.get("/api/civitai/models/{model_id}")
def api_civitai_model_detail(model_id: str) -> dict[str, Any]:
    try:
        return civitai_browser.get_model(model_id)
    except CivitaiApiError as exc:
        mapped = _civitai_error_response(exc)
        if isinstance(mapped, JSONResponse):
            return mapped
        raise mapped from exc


@router.get("/api/civitai/versions/{version_id}")
def api_civitai_version_detail(version_id: str) -> dict[str, Any]:
    try:
        return civitai_browser.get_version(version_id)
    except CivitaiApiError as exc:
        mapped = _civitai_error_response(exc)
        if isinstance(mapped, JSONResponse):
            return mapped
        raise mapped from exc


@router.get("/api/civitai/thumb")
def api_civitai_thumb(url: str = Query(..., min_length=8)) -> FileResponse:
    cached = fetch_and_cache_thumbnail(url)
    if not cached or not cached.exists():
        raise HTTPException(status_code=404, detail="Preview thumbnail unavailable.")
    media_type, _ = mimetypes.guess_type(str(cached))
    return FileResponse(path=str(cached), media_type=media_type or "image/jpeg")


# ----------------------------------------------------------------------
# HUGGING FACE BROWSE & DETAIL
# ----------------------------------------------------------------------


@router.get("/api/huggingface/search")
def api_huggingface_search(
    query: str = "",
    type: str = "",
    base: str = "",
    sort: str = "downloads",
    limit: int = 20,
    cursor: Optional[str] = None,
) -> dict[str, Any]:
    try:
        return hf_browser.search_models(
            query=query,
            model_type=type,
            base=base,
            sort=sort,
            limit=limit,
            cursor=cursor,
        )
    except HuggingFaceApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.get("/api/huggingface/models/{repo_id:path}")
def api_huggingface_model_detail(
    repo_id: str,
    revision: str = Query("main"),
) -> dict[str, Any]:
    try:
        return hf_browser.get_model_detail(repo_id, revision=revision)
    except HuggingFaceApiError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


# ----------------------------------------------------------------------
# HARDENED DOWNLOAD QUEUE
# ----------------------------------------------------------------------


@router.post("/api/models/downloads")
@router.post("/api/civitai/download")
def api_start_model_download(body: StartModelDownloadRequest) -> dict[str, Any]:
    if body.category.strip().lower() not in VALID_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid destination folder: {body.category!r}. Must be one of {', '.join(VALID_CATEGORIES)}.",
        )
    try:
        return model_manager.start_download(
            version_id=body.version_id,
            file_id=body.file_id,
            download_url=body.download_url,
            filename=body.filename,
            category=body.category,
            expected_sha256=body.expected_sha256,
            expected_size_bytes=body.expected_size_bytes,
            model_name=body.model_name,
            version_name=body.version_name,
            civitai_model_id=body.civitai_model_id,
            civitai_url=body.civitai_url,
            base_model=body.base_model,
            trigger_words=body.trigger_words,
            recommended_weight=body.recommended_weight,
            preview_url=body.preview_url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/models/huggingface/download")
def api_start_huggingface_download(body: StartHuggingFaceDownloadRequest) -> dict[str, Any]:
    if body.category.strip().lower() not in VALID_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid destination folder: {body.category!r}. Must be one of {', '.join(VALID_CATEGORIES)}.",
        )
    try:
        return model_manager.start_huggingface_download(
            url=body.url,
            repo_id=body.repo_id,
            filename=body.filename,
            revision=body.revision,
            category=body.category,
            save_filename=body.save_filename,
            model_name=body.model_name,
            expected_size_bytes=body.expected_size_bytes,
            hf_token=body.hf_token,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/models/upscalers/recommended")
def api_list_recommended_upscalers() -> dict[str, Any]:
    return {"items": get_recommended_upscalers()}


@router.get("/api/models/downloads")
@router.get("/api/downloads")
def api_list_model_downloads() -> dict[str, Any]:
    jobs = model_manager.list_downloads()
    active_count = sum(1 for j in jobs if j.get("status") in ("queued", "downloading", "verifying"))
    return {"jobs": jobs, "active_count": active_count}


@router.get("/api/models/downloads/{job_id}")
@router.get("/api/downloads/{job_id}")
def api_get_model_download(job_id: str) -> dict[str, Any]:
    job = model_manager.get_download(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Download job not found.")
    return job


@router.post("/api/models/downloads/{job_id}/cancel")
@router.post("/api/downloads/{job_id}/cancel")
def api_cancel_model_download(job_id: str, delete_part: bool = False) -> dict[str, Any]:
    job = model_manager.cancel_download(job_id, delete_part=delete_part)
    if not job:
        raise HTTPException(status_code=404, detail="Download job not found.")
    return job


@router.post("/api/models/downloads/{job_id}/resume")
@router.post("/api/downloads/{job_id}/resume")
def api_resume_model_download(job_id: str) -> dict[str, Any]:
    try:
        return model_manager.resume_download(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/api/models/downloads/{job_id}")
def api_dismiss_model_download(job_id: str) -> dict[str, Any]:
    try:
        ok = model_manager.dismiss_download(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not ok:
        raise HTTPException(status_code=404, detail="Download job not found.")
    return {"ok": True}


# ----------------------------------------------------------------------
# LOCAL MODEL LIBRARY
# ----------------------------------------------------------------------


@router.get("/api/models/library")
def api_list_local_library(
    category: Optional[str] = None,
    search: Optional[str] = None,
) -> dict[str, Any]:
    return model_manager.list_library(category=category, search=search)


@router.get("/api/models/library/{category}/{filename}/preview")
def api_local_model_preview(category: str, filename: str) -> FileResponse:
    try:
        preview = model_manager.get_preview_path(category, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not preview or not preview.exists():
        raise HTTPException(status_code=404, detail="No preview image cached for this model.")
    media_type, _ = mimetypes.guess_type(str(preview))
    return FileResponse(path=str(preview), media_type=media_type or "image/jpeg")


@router.put("/api/models/library/{category}/{filename}/metadata")
def api_update_local_model_metadata(
    category: str,
    filename: str,
    body: UpdateModelMetadataRequest,
) -> dict[str, Any]:
    try:
        meta = model_manager.update_metadata(
            category,
            filename,
            trigger_words=body.trigger_words,
            recommended_weight=body.recommended_weight,
            clear_recommended_weight=body.clear_recommended_weight,
            notes=body.notes,
            base_model=body.base_model,
            model_name=body.model_name,
        )
        return {"ok": True, "metadata": meta}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/api/models/library/{category}/{filename}")
def api_delete_local_model(category: str, filename: str) -> dict[str, Any]:
    try:
        return model_manager.delete_local_model(category, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/models/library/{category}/{filename}/identify")
def api_identify_local_model(category: str, filename: str) -> dict[str, Any]:
    try:
        return model_manager.identify_local_model(category, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CivitaiApiError as exc:
        mapped = _civitai_error_response(exc)
        if isinstance(mapped, JSONResponse):
            return mapped
        raise mapped from exc


# ----------------------------------------------------------------------
# STREAMING DOWNLOAD & CHUNKED UPLOAD OF LOCAL MODEL FILES
# ----------------------------------------------------------------------


class UploadInitRequest(BaseModel):
    category: str = Field(default="checkpoints")
    filename: str
    size_bytes: int = Field(ge=1)
    overwrite: bool = False


class UploadCompleteRequest(BaseModel):
    overwrite: Optional[bool] = None


def _upload_error(exc: Exception) -> HTTPException:
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, UploadConflictError):
        return HTTPException(
            status_code=409,
            detail={
                "message": str(exc),
                "received_bytes": exc.received_bytes,
                "exists": exc.exists,
            },
        )
    return HTTPException(status_code=400, detail=str(exc))


@router.get("/api/models/library/{category}/{filename}/download")
def api_download_local_model(category: str, filename: str) -> FileResponse:
    """Stream a local model file from disk to the browser as an attachment."""
    try:
        target = resolve_safe_model_path(category, filename, search_aliases=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Model not found: {category}/{filename}")
    # FileResponse streams the file from disk in chunks (constant memory) and sets
    # Content-Length / Content-Disposition: attachment; also supports Range requests.
    return FileResponse(
        path=str(target),
        media_type="application/octet-stream",
        filename=target.name,
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.post("/api/models/uploads/init")
def api_upload_init(body: UploadInitRequest) -> dict[str, Any]:
    try:
        return chunked_upload_manager.init_upload(
            category=body.category,
            filename=body.filename,
            size_bytes=body.size_bytes,
            overwrite=body.overwrite,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise _upload_error(exc) from exc


@router.get("/api/models/uploads/{upload_id}")
def api_upload_status(upload_id: str) -> dict[str, Any]:
    try:
        return chunked_upload_manager.status(upload_id)
    except (ValueError, FileNotFoundError) as exc:
        raise _upload_error(exc) from exc


@router.put("/api/models/uploads/{upload_id}/chunk")
async def api_upload_chunk(upload_id: str, request: Request, offset: int = Query(0, ge=0)) -> dict[str, Any]:
    """Append one raw (application/octet-stream) chunk at byte offset.

    The body is streamed straight to disk as it arrives, so memory stays bounded
    regardless of chunk size.
    """
    try:
        writer = await run_in_threadpool(chunked_upload_manager.begin_chunk, upload_id, offset)
    except (ValueError, FileNotFoundError) as exc:
        raise _upload_error(exc) from exc
    try:
        async for block in request.stream():
            await run_in_threadpool(writer.write, block)
    except (ValueError, FileNotFoundError) as exc:
        await run_in_threadpool(writer.abort)
        raise _upload_error(exc) from exc
    except BaseException:
        # Client disconnected / cancelled mid-chunk: drop the partial chunk.
        await run_in_threadpool(writer.abort)
        raise
    return await run_in_threadpool(writer.finish)


@router.post("/api/models/uploads/{upload_id}/complete")
def api_upload_complete(upload_id: str, body: Optional[UploadCompleteRequest] = None) -> dict[str, Any]:
    try:
        return chunked_upload_manager.complete(upload_id, overwrite=body.overwrite if body else None)
    except (ValueError, FileNotFoundError) as exc:
        raise _upload_error(exc) from exc


@router.delete("/api/models/uploads/{upload_id}")
def api_upload_cancel(upload_id: str) -> dict[str, Any]:
    try:
        return chunked_upload_manager.cancel(upload_id)
    except (ValueError, FileNotFoundError) as exc:
        raise _upload_error(exc) from exc

