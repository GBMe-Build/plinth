"""FastAPI routes for portable preference ratings, zip export/import, and preference training prep."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Body, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse

from app.services.preferences import preference_store

router = APIRouter(prefix="/api/preferences", tags=["preferences"])


@router.get("/ratings")
def api_get_preference_ratings(
    checkpoint: str = Query(default=""),
    model_family: str = Query(default=""),
) -> dict[str, Any]:
    return preference_store.get_summary(checkpoint=checkpoint, model_family=model_family)


@router.post("/rate")
def api_rate_image(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        return preference_store.rate_image(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/ratings")
def api_clear_preference_ratings() -> dict[str, Any]:
    return preference_store.clear_ratings()


@router.get("/export")
def api_export_preferences_zip() -> Response:
    data = preference_store.export_zip_bytes()
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="plinth-preferences.zip"'},
    )


@router.post("/import")
async def api_import_preferences_zip(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded zip file is empty.")
    try:
        return preference_store.import_zip_bytes(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/lora-targets")
def api_list_preference_lora_targets() -> dict[str, Any]:
    return {"targets": preference_store.list_lora_targets()}


@router.post("/prepare-training")
def api_prepare_preference_training(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        return preference_store.prepare_training_project(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/images/{filename}")
def api_get_imported_preference_image(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    cand = (preference_store.imported_images_dir / filename).resolve()
    try:
        cand.relative_to(preference_store.imported_images_dir.resolve())
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image path.") from exc
    if not cand.is_file():
        raise HTTPException(status_code=404, detail="Preference image not found.")
    return FileResponse(str(cand))
