"""Streaming checkpoint (Civitai) and VAE (Hugging Face) downloader with live progress.

SECURITY:
Civitai API key is read strictly from in-memory SessionSecrets, passed only in the
Authorization: Bearer header, and never logged or written to disk.
"""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlsplit
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx

from app.config import DEFAULT_CHECKPOINT, SDXL_FP16_FIX_VAE, get_paths
from app.services.civitai_browser import CIVITAI_ALLOWED_AUTH_HOSTS, CIVITAI_LEGAL_BLOCK_MESSAGE
from app.state import session_secrets
from app.services.download_security import is_safe_auth_url, redact_secrets, strip_url_credentials

_MAX_REDIRECTS = 10


def _safe_download_path(dest_dir: Path, name: str) -> Path:
    if (
        not name
        or name in (".", "..")
        or "/" in name
        or chr(92) in name
        or any(ord(c) < 32 or ord(c) == 127 for c in name)
    ):
        raise ValueError("Invalid model filename.")
    target = dest_dir / name
    if target.is_symlink() or target.resolve().parent != dest_dir.resolve():
        raise ValueError("Invalid model filename.")
    return target


class _LegalBlockError(RuntimeError):
    """CivitAI answered HTTP 451 (legal/regional restriction). Do not retry elsewhere."""


class DownloadManager:
    """Tracks active and completed background model downloads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in self._jobs.values()]

    def _update(self, job_id: str, **kwargs: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(kwargs)

    def start_civitai_download(
        self,
        version_id: str,
        file_id: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> dict[str, Any]:

        clean_version = re.sub(r"[^0-9]", "", str(version_id).strip())
        if not clean_version:
            raise ValueError("Invalid Civitai model version ID.")

        if clean_version == DEFAULT_CHECKPOINT["version_id"] and not filename:
            filename = DEFAULT_CHECKPOINT["filename"]
            file_id = file_id or DEFAULT_CHECKPOINT["file_id"]

        target_name = filename or f"civitai_model_{clean_version}.safetensors"
        dest_dir = get_paths()["checkpoints"]
        dest_path = _safe_download_path(dest_dir, target_name)

        job_id = uuid.uuid4().hex[:10]
        job = {
            "job_id": job_id,
            "kind": "checkpoint",
            "version_id": clean_version,
            "filename": target_name,
            "path": str(dest_path),
            "status": "starting",
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "percent": 0.0,
            "source_host": "",
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        thread = threading.Thread(
            target=self._run_civitai_download,
            args=(job_id, clean_version, file_id, dest_dir, target_name),
            daemon=True,
        )
        thread.start()
        return dict(job)

    def _run_civitai_download(
        self,
        job_id: str,
        version_id: str,
        file_id: Optional[str],
        dest_dir: Path,
        default_filename: str,
    ) -> None:
        api_key = session_secrets.get_civitai_key()

        hosts = ["https://civitai.com", "https://civitai.red"]
        query = f"?type=Model&format=SafeTensor"
        if file_id:
            clean_fid = re.sub(r"[^0-9]", "", str(file_id))
            if clean_fid:
                query += f"&fileId={clean_fid}"

        headers: dict[str, str] = {
            "User-Agent": "SDXL-LoRA-Studio/1.0",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        last_error = "Download failed"
        for host in hosts:
            url = f"{host}/api/download/models/{version_id}{query}"
            self._update(job_id, status="downloading", source_host=host, error=None)
            try:
                self._stream_download(
                    job_id=job_id,
                    url=url,
                    headers=headers,
                    dest_dir=dest_dir,
                    default_filename=default_filename,
                )
                return
            except _LegalBlockError as exc:
                last_error = str(exc)
                break
            except Exception as exc:
                # Never include headers or API key in error strings
                detail = redact_secrets(str(exc), [api_key])
                last_error = f"{host}: {type(exc).__name__}: {detail[:200]}"
                continue

        self._update(job_id, status="error", error=last_error)

    def start_vae_download(self) -> dict[str, Any]:
        dest_dir = get_paths()["vae"]
        filename = SDXL_FP16_FIX_VAE["filename"]
        dest_path = dest_dir / filename

        job_id = uuid.uuid4().hex[:10]
        job = {
            "job_id": job_id,
            "kind": "vae",
            "filename": filename,
            "path": str(dest_path),
            "status": "starting",
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "percent": 0.0,
            "source_host": "https://huggingface.co",
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job

        if dest_path.exists() and dest_path.stat().st_size > 1_000_000:
            self._update(
                job_id,
                status="completed",
                downloaded_bytes=dest_path.stat().st_size,
                total_bytes=dest_path.stat().st_size,
                percent=100.0,
            )
            return self.get_job(job_id) or job

        thread = threading.Thread(
            target=self._run_direct_download,
            args=(job_id, SDXL_FP16_FIX_VAE["url"], dest_dir, filename),
            daemon=True,
        )
        thread.start()
        return dict(job)

    def _run_direct_download(
        self, job_id: str, url: str, dest_dir: Path, filename: str
    ) -> None:
        self._update(job_id, status="downloading", error=None)
        try:
            self._stream_download(
                job_id=job_id,
                url=url,
                headers={"User-Agent": "SDXL-LoRA-Studio/1.0"},
                dest_dir=dest_dir,
                default_filename=filename,
            )
        except Exception as exc:
            detail = redact_secrets(str(exc), [session_secrets.get_hf_token()])
            self._update(job_id, status="error", error=f"{type(exc).__name__}: {detail[:200]}")

    def _stream_download(
        self,
        job_id: str,
        url: str,
        headers: dict[str, str],
        dest_dir: Path,
        default_filename: str,
    ) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        # Follow redirects manually so the CivitAI Authorization header is only ever sent
        # to official CivitAI hosts and is stripped on cross-host CDN redirects.
        with httpx.Client(follow_redirects=False, timeout=httpx.Timeout(30.0, read=120.0)) as client:
            current_url = strip_url_credentials(url)
            base_headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
            auth_value = next((v for k, v in headers.items() if k.lower() == "authorization"), "")
            for _hop in range(_MAX_REDIRECTS + 1):
                hop_headers = dict(base_headers)
                if auth_value and is_safe_auth_url(current_url, CIVITAI_ALLOWED_AUTH_HOSTS):
                    hop_headers["Authorization"] = auth_value
                with client.stream("GET", current_url, headers=hop_headers) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            raise RuntimeError("Redirect response missing Location header.")
                        current_url = strip_url_credentials(urljoin(current_url, location))
                        if urlsplit(current_url).scheme.lower() not in ("http", "https"):
                            raise RuntimeError("Unsupported redirect URL while downloading.")
                        continue
                    self._consume_download_response(resp, job_id, dest_dir, default_filename)
                    return
            raise RuntimeError("Too many redirects while downloading.")

    def _consume_download_response(
        self,
        resp: httpx.Response,
        job_id: str,
        dest_dir: Path,
        default_filename: str,
    ) -> None:
        if resp.status_code == 451:
            raise _LegalBlockError(CIVITAI_LEGAL_BLOCK_MESSAGE)
        if resp.status_code in (401, 403):
            raise RuntimeError(
                f"HTTP {resp.status_code}: CivitAI rejected this download (gated or requires login). "
                "Add your CivitAI API key in Models → Browse CivitAI, then retry."
            )
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}")

        resolved_name = default_filename
        cd = resp.headers.get("content-disposition", "")
        match = re.search(r'filename="?([^";]+)"?', cd)
        if match and default_filename.startswith("civitai_model_"):
            candidate = Path(match.group(1)).name
            if candidate.endswith(".safetensors"):
                resolved_name = candidate

        final_path = _safe_download_path(dest_dir, resolved_name)
        part_path = _safe_download_path(dest_dir, f".{resolved_name}.{job_id}.part")
        total = int(resp.headers.get("content-length") or 0)
        downloaded = 0

        self._update(
            job_id,
            filename=resolved_name,
            path=str(final_path),
            total_bytes=total,
        )

        try:
            with part_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    pct = round((downloaded / total) * 100.0, 1) if total > 0 else 0.0
                    self._update(
                        job_id,
                        downloaded_bytes=downloaded,
                        percent=pct,
                    )
            part_path.replace(final_path)
        except Exception:
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            raise

        self._update(
            job_id,
            status="completed",
            downloaded_bytes=downloaded,
            total_bytes=total or downloaded,
            percent=100.0,
        )


def list_local_models(kind: str) -> list[dict[str, Any]]:
    """List local .safetensors files in checkpoints or vae directory."""
    paths = get_paths()
    folder = paths["checkpoints"] if kind == "checkpoints" else paths["vae"]
    items: list[dict[str, Any]] = []
    if not folder.exists():
        return items
    for file in sorted(folder.glob("*.safetensors")):
        if file.is_file():
            size_mb = round(file.stat().st_size / (1024 * 1024), 1)
            items.append(
                {
                    "filename": file.name,
                    "path": str(file),
                    "size_mb": size_mb,
                }
            )
    return items


download_manager = DownloadManager()
