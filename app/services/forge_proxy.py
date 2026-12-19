"""Async proxy client for Forge Neo (/sdapi/v1/...) with graceful offline handling."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import httpx

from app.config import get_paths
from app.state import project_store


class ForgeOfflineError(RuntimeError):
    """Raised when Forge Neo is unreachable, still starting up, or returns an upstream error."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


def get_forge_base_url() -> str:
    """Return Forge Neo base URL (default: http://127.0.0.1:7860)."""
    return os.environ.get("FORGE_API_URL", "http://127.0.0.1:7860").rstrip("/")


async def forge_request(
    method: str,
    endpoint: str,
    *,
    json_body: Optional[dict[str, Any]] = None,
    timeout: float = 15.0,
) -> Any:
    """Forward a request to Forge Neo's /sdapi/v1/... API."""
    url = f"{get_forge_base_url()}{endpoint}"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.request(method, url, json=json_body)
    except httpx.ConnectError as exc:
        raise ForgeOfflineError(
            "Forge Neo is offline or still starting up on port 7860.", status_code=503
        ) from exc
    except httpx.TimeoutException as exc:
        raise ForgeOfflineError(
            "Forge Neo timed out while responding. It may still be loading a model.", status_code=504
        ) from exc
    except httpx.HTTPError as exc:
        raise ForgeOfflineError(f"Forge Neo connection error: {exc}", status_code=503) from exc

    if resp.status_code >= 400:
        detail = resp.text[:400] if resp.text else f"HTTP {resp.status_code}"
        raise ForgeOfflineError(f"Forge Neo error ({resp.status_code}): {detail}", status_code=resp.status_code)

    try:
        return resp.json()
    except ValueError:
        return {"raw": resp.text}


async def check_forge_status() -> dict[str, Any]:
    """Check whether Forge Neo API is reachable and report its active checkpoint."""
    base_url = get_forge_base_url()
    try:
        options = await forge_request("GET", "/sdapi/v1/options", timeout=3.5)
        current_model = ""
        if isinstance(options, dict):
            current_model = str(options.get("sd_model_checkpoint") or "")
        return {
            "online": True,
            "url": base_url,
            "current_model": current_model,
            "detail": "Connected to Forge Neo API",
        }
    except ForgeOfflineError as exc:
        return {
            "online": False,
            "url": base_url,
            "current_model": "",
            "detail": str(exc),
        }


def list_local_project_loras() -> list[dict[str, Any]]:
    """Collect trained LoRA epoch files from Plinth projects and /workspace/models/loras."""
    items: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for proj in project_store.list_projects():
        slug = proj.get("slug", "")
        proj_name = proj.get("name", slug)
        trigger = proj.get("trigger_word", "")
        out_dir = project_store.project_dir(slug) / "output"
        if not out_dir.exists():
            continue
        for f in sorted(out_dir.glob("*.safetensors")):
            if not f.is_file():
                continue
            stem = f.stem
            seen_names.add(stem.lower())
            items.append(
                {
                    "name": stem,
                    "alias": stem,
                    "path": str(f),
                    "source": "project",
                    "project_slug": slug,
                    "project_name": proj_name,
                    "trigger_word": trigger,
                    "size_mb": round(f.stat().st_size / (1024 * 1024), 1),
                }
            )

    loras_dir = get_paths()["loras"]
    if loras_dir.exists():
        for f in sorted(loras_dir.rglob("*.safetensors")):
            if not (f.is_file() or f.is_symlink()):
                continue
            stem = f.stem
            if stem.lower() in seen_names:
                continue
            seen_names.add(stem.lower())
            items.append(
                {
                    "name": stem,
                    "alias": stem,
                    "path": str(f),
                    "source": "local",
                    "project_slug": "",
                    "project_name": "",
                    "trigger_word": "",
                    "size_mb": round(f.stat().st_size / (1024 * 1024), 1) if f.exists() else 0.0,
                }
            )

    return items
