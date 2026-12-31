"""FastAPI routes for Experimental Training (limited-data LoRA self-improvement loop)."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import FileResponse

from app.services.experimental_loop import (
    AuxModelUnavailableError,
    experimental_loop_manager,
    list_experimental_options,
    resolve_snapshot_thumbnail,
)
from app.services.gpu_coordinator import GpuBusyError

router = APIRouter(prefix="/api/experimental", tags=["experimental"])


@router.get("/options")
def api_experimental_options() -> dict[str, Any]:
    return list_experimental_options()


@router.post("/start")
def api_experimental_start(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        return experimental_loop_manager.start(payload)
    except GpuBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except AuxModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/stop")
def api_experimental_stop() -> dict[str, Any]:
    return experimental_loop_manager.stop()


@router.get("/status")
def api_experimental_status(run_id: Optional[str] = Query(default=None)) -> dict[str, Any]:
    try:
        return experimental_loop_manager.get_status(run_id=run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/rollback")
def api_experimental_rollback(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    if "round" not in payload:
        raise HTTPException(status_code=400, detail="Missing 'round' in request body.")
    try:
        return experimental_loop_manager.rollback(int(payload["round"]))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/use-round")
def api_experimental_use_round(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    if "round" not in payload:
        raise HTTPException(status_code=400, detail="Missing 'round' in request body.")
    try:
        return experimental_loop_manager.use_round(
            int(payload["round"]),
            target_name=str(payload.get("name") or ""),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/candidate/{run}/{file}")
def api_experimental_candidate(run: str, file: str) -> FileResponse:
    try:
        path = experimental_loop_manager.resolve_candidate_file(run, file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(str(path), media_type="image/png")


@router.get("/snapshot-thumb/{snapshot_id}/{filename}")
def api_experimental_snapshot_thumb(snapshot_id: str, filename: str) -> FileResponse:
    try:
        path = resolve_snapshot_thumbnail(snapshot_id, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(str(path))
