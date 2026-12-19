"""Hardened resumable model download queue and Local Model Manager (Phase 2).

SECURITY & RELIABILITY:
- Public CivitAI downloads work WITHOUT an API key.
- Optional session CivitAI API key is read strictly from in-memory SessionSecrets and
  sent ONLY to official CivitAI hosts; cross-host redirects NEVER receive Authorization
  or token query parameters.
- Rejects HTTP 401/403, HTML/JSON error pages, and invalid safetensors headers so a
  login wall is NEVER saved as a .safetensors model.
- Checks free disk space before downloading, streams into hidden .part files with
  HTTP Range resume, verifies SHA256 when provided, and atomically renames on success.
- Local model deletion & metadata edits enforce strict path-traversal containment.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import unquote, urljoin, urlparse

import httpx

from app.config import get_paths
from app.services.civitai_browser import (
    CIVITAI_ALLOWED_AUTH_HOSTS,
    CIVITAI_API_HOSTS,
    USER_AGENT,
    civitai_browser,
    fetch_and_cache_thumbnail,
)
from app.services.safetensors_io import inspect_safetensors
from app.state import session_secrets

VALID_CATEGORIES = ("checkpoints", "loras", "vae", "text_encoder", "embeddings")
CATEGORY_LABELS = {
    "checkpoints": "Checkpoints",
    "loras": "LoRAs",
    "vae": "VAEs",
    "text_encoder": "Text Encoders",
    "embeddings": "Embeddings",
}

ALLOWED_MODEL_EXTENSIONS = {".safetensors", ".pt", ".bin"}
FORBIDDEN_EXTENSIONS = {
    ".ckpt",
    ".pickle",
    ".pkl",
    ".zip",
    ".tar",
    ".gz",
    ".exe",
    ".sh",
    ".py",
    ".js",
    ".html",
    ".htm",
    ".json",
    ".xml",
}
PREVIEW_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".gif")

# Default 512 MB safety headroom when checking free disk space
DEFAULT_DISK_HEADROOM_BYTES = 512 * 1024 * 1024
MAX_REDIRECTS = 10

_BLOCKED_CONTENT_TYPES = (
    "text/html",
    "application/json",
    "text/plain",
    "application/xml",
    "text/xml",
    "application/xhtml+xml",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_category_dir(category: str) -> Path:
    cat = (category or "").strip().lower()
    if cat not in VALID_CATEGORIES:
        raise ValueError(f"Unsupported model category: {category!r}")
    d = get_paths()[cat]
    d.mkdir(parents=True, exist_ok=True)
    return d


def resolve_safe_model_path(category: str, filename: str) -> Path:
    """Resolve filename strictly inside the category's model directory."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
        raise ValueError("Invalid model filename.")
    if filename.startswith("."):
        raise ValueError("Hidden files cannot be accessed.")
    base_dir = get_category_dir(category).resolve()
    target = (base_dir / filename).resolve()
    if target.parent != base_dir:
        raise ValueError("Path traversal rejected.")
    return target


def parse_content_disposition_filename(header_value: Optional[str]) -> Optional[str]:
    """Extract filename from Content-Disposition (supports RFC 5987 filename* and filename=)."""
    if not header_value:
        return None
    # Prefer RFC 5987 filename*=UTF-8''...
    m_star = re.search(r"filename\*\s*=\s*([^;]+)", header_value, re.IGNORECASE)
    if m_star:
        val = m_star.group(1).strip().strip('"').strip("'")
        if "''" in val:
            val = val.split("''", 1)[1]
        decoded = unquote(val)
        if decoded:
            return decoded

    m_plain = re.search(r'filename\s*=\s*"([^"]+)"', header_value, re.IGNORECASE)
    if m_plain:
        return unquote(m_plain.group(1))

    m_unquoted = re.search(r"filename\s*=\s*([^;\s]+)", header_value, re.IGNORECASE)
    if m_unquoted:
        return unquote(m_unquoted.group(1).strip('"').strip("'"))

    return None


def sanitize_model_filename(
    raw_name: Optional[str],
    fallback_name: str = "model.safetensors",
    category: str = "checkpoints",
) -> str:
    """Sanitize an untrusted filename into a safe basename with an allowed model extension."""
    candidate = (raw_name or "").replace("\\", "/").strip()
    candidate = candidate.split("/")[-1] if candidate else ""
    candidate = re.sub(r"[\x00-\x1f\x7f]+", "", candidate)
    candidate = candidate.lstrip(".").strip()
    candidate = re.sub(r"[^A-Za-z0-9._\- ]+", "_", candidate)
    candidate = re.sub(r"\s+", "_", candidate).strip("._-")

    if not candidate or candidate in {".", ".."}:
        candidate = fallback_name

    p = Path(candidate)
    ext = p.suffix.lower()
    stem = re.sub(r"_+", "_", p.stem).strip("._-") or "model"

    if ext in FORBIDDEN_EXTENSIONS:
        raise ValueError(f"Unsupported or unsafe model file extension: {ext}")

    if ext not in ALLOWED_MODEL_EXTENSIONS:
        if category == "embeddings" and ext == ".pt":
            ext = ".pt"
        else:
            # Strip unknown extension if it looks junky, append .safetensors
            ext = ".safetensors"

    # Cap filename length safely
    if len(stem) > 140:
        stem = stem[:140].rstrip("._-")

    return f"{stem}{ext}"


def validate_safetensors_file(path: Path) -> tuple[bool, str]:
    """Validate that a downloaded .safetensors file has a valid binary header and JSON metadata."""
    try:
        size = path.stat().st_size
        if size < 16:
            return False, "File is too small to be a valid safetensors model."
        with path.open("rb") as fh:
            prefix = fh.read(8)
            if len(prefix) < 8:
                return False, "File header is truncated."
            header_len = struct.unpack("<Q", prefix)[0]
            # Reject absurd header sizes (e.g. HTML/text misinterpreted as little-endian u64)
            if header_len == 0 or header_len > 100 * 1024 * 1024 or (8 + header_len) > size:
                return False, "Invalid safetensors header length (file may be HTML or corrupted)."
            raw_header = fh.read(header_len)
            parsed = json.loads(raw_header.decode("utf-8"))
            if not isinstance(parsed, dict) or not parsed:
                return False, "Safetensors header JSON is empty or malformed."
            return True, ""
    except Exception as exc:
        return False, f"Invalid safetensors file: {exc}"


def _looks_like_html_or_json(chunk: bytes) -> bool:
    head = chunk.lstrip()[:64].lower()
    return head.startswith((b"<!doctype", b"<html", b"<?xml", b'{"error', b'{"message', b'{"code'))


def _is_civitai_auth_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in CIVITAI_ALLOWED_AUTH_HOSTS


def _sidecar_path_for(model_path: Path) -> Path:
    return Path(f"{model_path}.plinth.json")


def _find_preview_for(model_path: Path) -> Optional[Path]:
    for ext in PREVIEW_EXTENSIONS:
        cand = Path(f"{model_path}.preview{ext}")
        if cand.exists() and cand.is_file():
            return cand
    # Also support stem.preview.<ext> (A1111/Forge convention)
    for ext in PREVIEW_EXTENSIONS:
        cand = model_path.with_name(f"{model_path.stem}.preview{ext}")
        if cand.exists() and cand.is_file():
            return cand
    return None


def read_sidecar(model_path: Path) -> dict[str, Any]:
    sc = _sidecar_path_for(model_path)
    if not sc.exists():
        return {}
    try:
        data = json.loads(sc.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def write_sidecar(model_path: Path, data: dict[str, Any]) -> Path:
    sc = _sidecar_path_for(model_path)
    tmp = sc.with_suffix(sc.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(sc)
    return sc


def compute_sha256(path: Path, cancel_event: Optional[threading.Event] = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Cancelled during SHA256 verification")
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def _trigger_forge_refresh(category: str) -> None:
    """Best-effort refresh of Forge Neo's model cache when local models change."""
    base_url = os.environ.get("FORGE_BASE_URL", "http://127.0.0.1:7860").rstrip("/")
    endpoints = ["/sdapi/v1/refresh-checkpoints"]
    if category == "loras":
        endpoints = ["/sdapi/v1/refresh-loras"]
    elif category in ("vae", "text_encoder"):
        endpoints = ["/sdapi/v1/refresh-vae", "/sdapi/v1/refresh-checkpoints"]
    try:
        with httpx.Client(timeout=4.0) as client:
            for ep in endpoints:
                try:
                    client.post(f"{base_url}{ep}")
                except Exception:
                    pass
    except Exception:
        pass


class ModelManager:
    """Manages hardened resumable downloads and the local model library."""

    def __init__(
        self,
        *,
        disk_headroom_bytes: int = DEFAULT_DISK_HEADROOM_BYTES,
        http_client_factory: Optional[Callable[[], httpx.Client]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._inspect_cache: dict[tuple[str, float, int], dict[str, Any]] = {}
        self._disk_headroom_bytes = disk_headroom_bytes
        self._http_client_factory = http_client_factory
        self._loaded_state_path: Optional[Path] = None

    def _state_file(self) -> Path:
        root = get_paths()["root"] / "plinth"
        root.mkdir(parents=True, exist_ok=True)
        return root / "downloads_state.json"

    def _ensure_state_loaded(self) -> None:
        sf = self._state_file()
        with self._lock:
            if self._loaded_state_path == sf:
                return
            self._loaded_state_path = sf
            self._jobs = {}
            self._cancel_events = {}
            if sf.exists():
                try:
                    raw = json.loads(sf.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        for item in raw:
                            if not isinstance(item, dict) or not item.get("job_id"):
                                continue
                            # Any job that was mid-download before a server restart becomes resumable
                            if item.get("status") in ("queued", "downloading", "verifying"):
                                item["status"] = "cancelled"
                                item["error"] = "Interrupted by server restart — click Resume to continue."
                            self._jobs[item["job_id"]] = item
                except Exception:
                    pass

    def _persist_state_locked(self) -> None:
        try:
            sf = self._state_file()
            # Keep most recent 50 download entries
            items = sorted(
                self._jobs.values(),
                key=lambda j: j.get("created_at", ""),
                reverse=True,
            )[:50]
            tmp = sf.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(items, indent=2), encoding="utf-8")
            tmp.replace(sf)
        except Exception:
            pass

    def _update_job(self, job_id: str, persist: bool = False, **kwargs: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.update(kwargs)
            job["updated_at"] = _now_iso()
            if persist:
                self._persist_state_locked()

    def _make_client(self) -> httpx.Client:
        if self._http_client_factory is not None:
            return self._http_client_factory()
        return httpx.Client(
            timeout=httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0),
            follow_redirects=False,
        )

    # ------------------------------------------------------------------
    # DOWNLOAD QUEUE API
    # ------------------------------------------------------------------

    def list_downloads(self) -> list[dict[str, Any]]:
        self._ensure_state_loaded()
        with self._lock:
            return sorted(
                [dict(j) for j in self._jobs.values()],
                key=lambda j: j.get("created_at", ""),
                reverse=True,
            )

    def get_download(self, job_id: str) -> Optional[dict[str, Any]]:
        self._ensure_state_loaded()
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def start_download(
        self,
        *,
        version_id: Optional[str] = None,
        file_id: Optional[str] = None,
        download_url: Optional[str] = None,
        filename: Optional[str] = None,
        category: str = "checkpoints",
        expected_sha256: Optional[str] = None,
        expected_size_bytes: int = 0,
        model_name: str = "",
        version_name: str = "",
        civitai_model_id: Optional[int] = None,
        civitai_url: str = "",
        base_model: str = "",
        trigger_words: Optional[list[str]] = None,
        recommended_weight: Optional[float] = None,
        preview_url: str = "",
        run_sync: bool = False,
    ) -> dict[str, Any]:
        self._ensure_state_loaded()
        cat = (category or "checkpoints").strip().lower()
        dest_dir = get_category_dir(cat)

        clean_version = re.sub(r"[^0-9]", "", str(version_id or ""))
        clean_file = re.sub(r"[^0-9]", "", str(file_id or ""))

        if not clean_version and not download_url:
            raise ValueError("Either version_id or download_url is required.")

        fallback_name = f"civitai_{clean_version or 'model'}.safetensors"
        safe_filename = sanitize_model_filename(filename, fallback_name=fallback_name, category=cat)

        # Pre-check disk space if expected size is known
        part_path = dest_dir / f".{safe_filename}.part"
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        if expected_size_bytes > 0:
            remaining = max(0, int(expected_size_bytes) - existing_bytes)
            free_bytes = shutil.disk_usage(dest_dir).free
            if free_bytes < (remaining + self._disk_headroom_bytes):
                raise ValueError(
                    f"Insufficient disk space: need {(remaining + self._disk_headroom_bytes) / (1024**3):.2f} GB "
                    f"(including headroom), but only {free_bytes / (1024**3):.2f} GB free."
                )

        job_id = uuid.uuid4().hex[:12]
        now = _now_iso()
        job: dict[str, Any] = {
            "job_id": job_id,
            "kind": "download",
            "category": cat,
            "filename": safe_filename,
            "part_path": str(part_path),
            "final_path": str(dest_dir / safe_filename),
            "version_id": clean_version,
            "file_id": clean_file,
            "download_url": (download_url or "").strip(),
            "expected_sha256": (expected_sha256 or "").strip().lower(),
            "expected_size_bytes": int(expected_size_bytes or 0),
            "model_name": model_name or Path(safe_filename).stem,
            "version_name": version_name or "",
            "civitai_model_id": civitai_model_id,
            "civitai_url": civitai_url or (f"https://civitai.com/models/{civitai_model_id}" if civitai_model_id else ""),
            "base_model": base_model or "",
            "trigger_words": [str(w).strip() for w in (trigger_words or []) if str(w).strip()],
            "recommended_weight": recommended_weight,
            "preview_url": (preview_url or "").strip(),
            "status": "queued",
            "downloaded_bytes": existing_bytes,
            "total_bytes": int(expected_size_bytes or 0),
            "percent": 0.0,
            "speed_mbps": 0.0,
            "eta_seconds": None,
            "needs_api_key": False,
            "sha256": "",
            "error": None,
            "created_at": now,
            "updated_at": now,
        }

        cancel_ev = threading.Event()
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_ev
            self._persist_state_locked()

        if run_sync:
            self._run_download_job(job_id)
            return self.get_download(job_id) or dict(job)

        t = threading.Thread(target=self._run_download_job, args=(job_id,), daemon=True)
        t.start()
        return dict(job)

    def cancel_download(self, job_id: str, delete_part: bool = False) -> Optional[dict[str, Any]]:
        self._ensure_state_loaded()
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            ev = self._cancel_events.get(job_id)
            if ev:
                ev.set()
            if job.get("status") in ("queued", "downloading", "verifying"):
                job["status"] = "cancelled"
                job["speed_mbps"] = 0.0
                job["eta_seconds"] = None
                job["updated_at"] = _now_iso()
            part_path = Path(job["part_path"]) if job.get("part_path") else None
            if delete_part and part_path and part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
                job["downloaded_bytes"] = 0
                job["percent"] = 0.0
            self._persist_state_locked()
            return dict(job)

    def resume_download(self, job_id: str, run_sync: bool = False) -> dict[str, Any]:
        self._ensure_state_loaded()
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                raise KeyError(f"Download job not found: {job_id}")
            if job.get("status") in ("queued", "downloading", "verifying"):
                return dict(job)
            if job.get("status") == "completed":
                return dict(job)
            job["status"] = "queued"
            job["error"] = None
            job["needs_api_key"] = False
            job["updated_at"] = _now_iso()
            self._cancel_events[job_id] = threading.Event()
            self._persist_state_locked()

        if run_sync:
            self._run_download_job(job_id)
            return self.get_download(job_id) or {}

        t = threading.Thread(target=self._run_download_job, args=(job_id,), daemon=True)
        t.start()
        return self.get_download(job_id) or {}

    def dismiss_download(self, job_id: str) -> bool:
        self._ensure_state_loaded()
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job.get("status") in ("queued", "downloading", "verifying"):
                raise ValueError("Cannot dismiss an active download; cancel it first.")
            self._jobs.pop(job_id, None)
            self._cancel_events.pop(job_id, None)
            self._persist_state_locked()
            return True

    def _candidate_download_urls(self, job: dict[str, Any]) -> list[str]:
        urls: list[str] = []
        direct = (job.get("download_url") or "").strip()
        if direct:
            urls.append(direct)
        version_id = job.get("version_id") or ""
        file_id = job.get("file_id") or ""
        if version_id:
            qs = "?type=Model&format=SafeTensor"
            if file_id:
                qs += f"&fileId={file_id}"
            for host in CIVITAI_API_HOSTS:
                u = f"{host}/api/download/models/{version_id}{qs}"
                if u not in urls:
                    urls.append(u)
        return urls

    def _run_download_job(self, job_id: str) -> None:
        job = self.get_download(job_id)
        if not job:
            return
        with self._lock:
            cancel_ev = self._cancel_events.get(job_id) or threading.Event()
            self._cancel_events[job_id] = cancel_ev

        urls = self._candidate_download_urls(job)
        if not urls:
            self._update_job(job_id, persist=True, status="error", error="No download URL available.")
            return

        last_error = "Download failed."
        needs_key = False
        for url in urls:
            if cancel_ev.is_set():
                self._update_job(job_id, persist=True, status="cancelled", speed_mbps=0.0, eta_seconds=None)
                return
            try:
                self._download_from_url(job_id, url, cancel_ev)
                return
            except InterruptedError:
                self._update_job(job_id, persist=True, status="cancelled", speed_mbps=0.0, eta_seconds=None)
                return
            except _AuthRequiredError as exc:
                last_error = str(exc)
                needs_key = exc.needs_api_key
                break
            except _FatalDownloadError as exc:
                last_error = str(exc)
                break
            except Exception as exc:
                last_error = str(exc)
                continue

        self._update_job(
            job_id,
            persist=True,
            status="error",
            error=last_error,
            needs_api_key=needs_key,
            speed_mbps=0.0,
            eta_seconds=None,
        )

    def _download_from_url(self, job_id: str, start_url: str, cancel_ev: threading.Event) -> None:
        job = self.get_download(job_id)
        if not job:
            return
        cat = job["category"]
        dest_dir = get_category_dir(cat)
        filename = job["filename"]
        part_path = Path(job["part_path"])
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0

        self._update_job(job_id, persist=True, status="downloading", error=None, needs_api_key=False)

        api_key = session_secrets.get_civitai_key()
        current_url = start_url

        with self._make_client() as client:
            # Manual redirect loop so we NEVER leak Authorization to cross-host CDNs
            for hop in range(MAX_REDIRECTS + 1):
                if cancel_ev.is_set():
                    raise InterruptedError("Cancelled")

                headers: dict[str, str] = {"User-Agent": USER_AGENT}
                if api_key and _is_civitai_auth_host(current_url):
                    headers["Authorization"] = f"Bearer {api_key}"
                if existing_bytes > 0:
                    headers["Range"] = f"bytes={existing_bytes}-"

                with client.stream("GET", current_url, headers=headers) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            raise _FatalDownloadError("Redirect response missing Location header.")
                        if hop == MAX_REDIRECTS:
                            raise _FatalDownloadError("Too many redirects while downloading.")
                        current_url = urljoin(current_url, location)
                        continue

                    if resp.status_code in (401, 403):
                        if not api_key:
                            raise _AuthRequiredError(
                                "This model requires a CivitAI API key (gated, early-access, or NSFW). "
                                "Set your session API key in the Models tab and click Resume.",
                                needs_api_key=True,
                            )
                        raise _AuthRequiredError(
                            f"CivitAI denied access (HTTP {resp.status_code}). Check your session API key "
                            "or confirm you have access to this gated/early-access model.",
                            needs_api_key=False,
                        )

                    if resp.status_code == 416 and existing_bytes > 0:
                        # Range not satisfiable -> remove stale .part and restart from 0
                        try:
                            part_path.unlink()
                        except OSError:
                            pass
                        existing_bytes = 0
                        continue

                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code} while downloading model.")

                    ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                    if any(ctype.startswith(blocked) for blocked in _BLOCKED_CONTENT_TYPES):
                        raise _FatalDownloadError(
                            f"Server returned {ctype!r} instead of a model binary "
                            "(possible CivitAI login wall or error page). Nothing was saved."
                        )

                    # Refine filename from Content-Disposition if default placeholder was used
                    cd_name = parse_content_disposition_filename(resp.headers.get("content-disposition"))
                    if cd_name and filename.startswith("civitai_"):
                        try:
                            refined = sanitize_model_filename(cd_name, fallback_name=filename, category=cat)
                            if refined != filename:
                                new_part = dest_dir / f".{refined}.part"
                                if part_path.exists() and not new_part.exists():
                                    part_path.replace(new_part)
                                filename = refined
                                part_path = new_part
                                self._update_job(
                                    job_id,
                                    filename=filename,
                                    part_path=str(part_path),
                                    final_path=str(dest_dir / filename),
                                )
                        except ValueError as exc:
                            raise _FatalDownloadError(str(exc)) from exc

                    # Determine total size & resume mode
                    is_partial = resp.status_code == 206 and existing_bytes > 0
                    content_len_hdr = resp.headers.get("content-length")
                    content_len = int(content_len_hdr) if (content_len_hdr and content_len_hdr.isdigit()) else 0
                    if is_partial:
                        total_bytes = existing_bytes + content_len if content_len > 0 else job.get("total_bytes", 0)
                        downloaded = existing_bytes
                        open_mode = "ab"
                    else:
                        total_bytes = content_len or job.get("total_bytes", 0)
                        downloaded = 0
                        open_mode = "wb"

                    # Disk space check against remaining bytes
                    remaining = max(0, total_bytes - downloaded) if total_bytes > 0 else 0
                    free_bytes = shutil.disk_usage(dest_dir).free
                    if remaining > 0 and free_bytes < (remaining + self._disk_headroom_bytes):
                        raise _FatalDownloadError(
                            f"Insufficient disk space: need {(remaining + self._disk_headroom_bytes) / (1024**3):.2f} GB "
                            f"(including headroom), only {free_bytes / (1024**3):.2f} GB free."
                        )

                    self._update_job(
                        job_id,
                        downloaded_bytes=downloaded,
                        total_bytes=total_bytes,
                        percent=round((downloaded / total_bytes) * 100.0, 2) if total_bytes > 0 else 0.0,
                    )

                    t_start = time.monotonic()
                    bytes_since_start = 0
                    last_report = t_start
                    checked_magic = is_partial

                    with part_path.open(open_mode) as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if cancel_ev.is_set():
                                raise InterruptedError("Cancelled")
                            if not chunk:
                                continue
                            if not checked_magic:
                                checked_magic = True
                                if _looks_like_html_or_json(chunk):
                                    fh.close()
                                    try:
                                        part_path.unlink()
                                    except OSError:
                                        pass
                                    raise _FatalDownloadError(
                                        "Downloaded payload starts with HTML/JSON instead of model weights "
                                        "(possible CivitAI login wall). Partial file removed."
                                    )
                            fh.write(chunk)
                            downloaded += len(chunk)
                            bytes_since_start += len(chunk)

                            now_m = time.monotonic()
                            if (now_m - last_report) >= 0.25 or (total_bytes > 0 and downloaded >= total_bytes):
                                elapsed = max(0.001, now_m - t_start)
                                speed_bps = bytes_since_start / elapsed
                                speed_mbps = round(speed_bps / (1024 * 1024), 2)
                                eta = (
                                    round(max(0, total_bytes - downloaded) / speed_bps, 1)
                                    if (total_bytes > 0 and speed_bps > 0)
                                    else None
                                )
                                pct = round((downloaded / total_bytes) * 100.0, 2) if total_bytes > 0 else 0.0
                                self._update_job(
                                    job_id,
                                    downloaded_bytes=downloaded,
                                    total_bytes=total_bytes,
                                    percent=min(pct, 99.9) if pct >= 100 else pct,
                                    speed_mbps=speed_mbps,
                                    eta_seconds=eta,
                                )
                                last_report = now_m

                    # Stream finished -> verify & finalize
                    self._update_job(job_id, status="verifying", speed_mbps=0.0, eta_seconds=0.0)

                    if filename.lower().endswith(".safetensors"):
                        ok_st, err_st = validate_safetensors_file(part_path)
                        if not ok_st:
                            try:
                                part_path.unlink()
                            except OSError:
                                pass
                            raise _FatalDownloadError(err_st)

                    actual_sha = compute_sha256(part_path, cancel_event=cancel_ev)
                    expected_sha = (job.get("expected_sha256") or "").strip().lower()
                    if expected_sha and actual_sha != expected_sha:
                        try:
                            part_path.unlink()
                        except OSError:
                            pass
                        raise _FatalDownloadError(
                            f"SHA256 checksum mismatch (expected {expected_sha[:12]}…, got {actual_sha[:12]}…). "
                            "Corrupted partial file removed."
                        )

                    # Collision-safe final path
                    final_path = dest_dir / filename
                    if final_path.exists():
                        stem = final_path.stem
                        ext = final_path.suffix
                        idx = 1
                        while final_path.exists():
                            final_path = dest_dir / f"{stem}_{idx}{ext}"
                            idx += 1
                        filename = final_path.name

                    os.replace(part_path, final_path)

                    # Cache preview thumbnail (best-effort)
                    preview_filename = ""
                    preview_url = (job.get("preview_url") or "").strip()
                    if preview_url:
                        saved_prev = fetch_and_cache_thumbnail(
                            preview_url,
                            dest_path=Path(f"{final_path}.preview.jpg"),
                        )
                        if saved_prev:
                            preview_filename = saved_prev.name

                    # Save sidecar metadata
                    sidecar_data = {
                        "model_name": job.get("model_name") or final_path.stem,
                        "version_name": job.get("version_name") or "",
                        "civitai_model_id": job.get("civitai_model_id"),
                        "civitai_version_id": job.get("version_id") or "",
                        "civitai_file_id": job.get("file_id") or "",
                        "civitai_url": job.get("civitai_url") or "",
                        "base_model": job.get("base_model") or "",
                        "category": cat,
                        "trigger_words": job.get("trigger_words") or [],
                        "recommended_weight": job.get("recommended_weight"),
                        "notes": "",
                        "sha256": actual_sha,
                        "preview_file": preview_filename,
                        "downloaded_at": _now_iso(),
                    }
                    write_sidecar(final_path, sidecar_data)

                    final_size = final_path.stat().st_size
                    self._update_job(
                        job_id,
                        persist=True,
                        status="completed",
                        filename=filename,
                        final_path=str(final_path),
                        downloaded_bytes=final_size,
                        total_bytes=final_size,
                        percent=100.0,
                        speed_mbps=0.0,
                        eta_seconds=0.0,
                        sha256=actual_sha,
                        error=None,
                    )

                    # Best-effort Forge refresh in background
                    threading.Thread(target=_trigger_forge_refresh, args=(cat,), daemon=True).start()
                    return

    # ------------------------------------------------------------------
    # LOCAL MODEL LIBRARY API
    # ------------------------------------------------------------------

    def _inspect_lightweight(self, model_path: Path) -> dict[str, Any]:
        if model_path.suffix.lower() != ".safetensors":
            return {}
        try:
            st = model_path.stat()
            cache_key = (str(model_path), st.st_mtime, st.st_size)
            with self._lock:
                cached = self._inspect_cache.get(cache_key)
                if cached is not None:
                    return cached
            info = inspect_safetensors(model_path)
            result = {
                "architecture": info.get("architecture") or "",
                "kind": info.get("kind") or "",
                "embedded_triggers": [
                    t["word"]
                    for t in (info.get("trigger_words") or [])
                    if isinstance(t, dict) and t.get("word")
                ][:12],
            }
            with self._lock:
                if len(self._inspect_cache) > 512:
                    self._inspect_cache.clear()
                self._inspect_cache[cache_key] = result
            return result
        except Exception:
            return {}

    def list_library(
        self,
        category: Optional[str] = None,
        search: Optional[str] = None,
    ) -> dict[str, Any]:
        cats = [category.strip().lower()] if (category and category.strip().lower() in VALID_CATEGORIES) else list(VALID_CATEGORIES)
        needle = (search or "").strip().lower()

        items: list[dict[str, Any]] = []
        counts: dict[str, int] = {c: 0 for c in VALID_CATEGORIES}

        for cat in VALID_CATEGORIES:
            cat_dir = get_category_dir(cat)
            if not cat_dir.exists():
                continue
            for p in sorted(cat_dir.iterdir(), key=lambda x: x.name.lower()):
                if not p.is_file() or p.name.startswith("."):
                    continue
                if p.name.endswith(".plinth.json") or ".preview." in p.name.lower():
                    continue
                if p.suffix.lower() not in ALLOWED_MODEL_EXTENSIONS and p.suffix.lower() != ".ckpt":
                    continue
                counts[cat] += 1
                if cat not in cats:
                    continue

                sidecar = read_sidecar(p)
                inspected = self._inspect_lightweight(p) if not sidecar.get("base_model") else {}
                st = p.stat()
                preview_path = _find_preview_for(p)
                trigger_words = sidecar.get("trigger_words")
                if not isinstance(trigger_words, list):
                    trigger_words = []
                if not trigger_words and inspected.get("embedded_triggers"):
                    trigger_words = list(inspected["embedded_triggers"])

                entry = {
                    "category": cat,
                    "category_label": CATEGORY_LABELS.get(cat, cat),
                    "filename": p.name,
                    "name": sidecar.get("model_name") or p.stem,
                    "version_name": sidecar.get("version_name") or "",
                    "path": str(p),
                    "size_bytes": st.st_size,
                    "modified_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                    "base_model": sidecar.get("base_model") or inspected.get("architecture") or "",
                    "architecture": inspected.get("architecture") or sidecar.get("base_model") or "",
                    "trigger_words": [str(w).strip() for w in trigger_words if str(w).strip()],
                    "recommended_weight": sidecar.get("recommended_weight"),
                    "notes": sidecar.get("notes") or "",
                    "civitai_url": sidecar.get("civitai_url") or "",
                    "civitai_model_id": sidecar.get("civitai_model_id"),
                    "civitai_version_id": sidecar.get("civitai_version_id") or "",
                    "sha256": sidecar.get("sha256") or "",
                    "has_sidecar": bool(sidecar),
                    "preview_url": (
                        f"/api/models/library/{cat}/{p.name}/preview"
                        if preview_path is not None
                        else ""
                    ),
                }

                if needle:
                    haystack = " ".join(
                        [
                            entry["filename"],
                            entry["name"],
                            entry["base_model"],
                            " ".join(entry["trigger_words"]),
                            entry["notes"],
                        ]
                    ).lower()
                    if needle not in haystack:
                        continue
                items.append(entry)

        return {
            "items": items,
            "counts": counts,
            "total": sum(counts.values()),
        }

    def get_preview_path(self, category: str, filename: str) -> Optional[Path]:
        target = resolve_safe_model_path(category, filename)
        if not target.exists():
            return None
        return _find_preview_for(target)

    def update_metadata(
        self,
        category: str,
        filename: str,
        *,
        trigger_words: Optional[list[str]] = None,
        recommended_weight: Optional[float] = None,
        clear_recommended_weight: bool = False,
        notes: Optional[str] = None,
        base_model: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> dict[str, Any]:
        target = resolve_safe_model_path(category, filename)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Model not found: {category}/{filename}")

        sidecar = read_sidecar(target)
        if trigger_words is not None:
            sidecar["trigger_words"] = [str(w).strip() for w in trigger_words if str(w).strip()]
        if clear_recommended_weight:
            sidecar["recommended_weight"] = None
        elif recommended_weight is not None:
            sidecar["recommended_weight"] = round(float(recommended_weight), 3)
        if notes is not None:
            sidecar["notes"] = str(notes).strip()
        if base_model is not None:
            sidecar["base_model"] = str(base_model).strip()
        if model_name is not None and str(model_name).strip():
            sidecar["model_name"] = str(model_name).strip()
        sidecar["category"] = category
        sidecar["updated_at"] = _now_iso()
        write_sidecar(target, sidecar)
        return sidecar

    def delete_local_model(self, category: str, filename: str) -> dict[str, Any]:
        target = resolve_safe_model_path(category, filename)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Model not found: {category}/{filename}")

        # Refuse to delete if an active download is targeting this file
        self._ensure_state_loaded()
        target_str = str(target.resolve())
        with self._lock:
            for job in self._jobs.values():
                if job.get("status") in ("queued", "downloading", "verifying"):
                    if job.get("final_path") and str(Path(job["final_path"]).resolve()) == target_str:
                        raise ValueError("Cannot delete a model while a download is actively writing to it.")

        removed_files: list[str] = []
        target.unlink()
        removed_files.append(target.name)

        sc = _sidecar_path_for(target)
        if sc.exists():
            sc.unlink()
            removed_files.append(sc.name)

        for ext in PREVIEW_EXTENSIONS:
            for cand in (
                Path(f"{target}.preview{ext}"),
                target.with_name(f"{target.stem}.preview{ext}"),
            ):
                if cand.exists() and cand.is_file():
                    cand.unlink()
                    removed_files.append(cand.name)

        threading.Thread(target=_trigger_forge_refresh, args=(category,), daemon=True).start()
        return {"ok": True, "deleted": removed_files}

    def identify_local_model(self, category: str, filename: str) -> dict[str, Any]:
        """Compute SHA256 of a local model and look it up on CivitAI by-hash to populate its sidecar."""
        target = resolve_safe_model_path(category, filename)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"Model not found: {category}/{filename}")

        sha = compute_sha256(target)
        ver = civitai_browser.get_version_by_hash(sha)
        sidecar = read_sidecar(target)
        sidecar.update(
            {
                "model_name": ver.get("model_name") or sidecar.get("model_name") or target.stem,
                "version_name": ver.get("name") or sidecar.get("version_name") or "",
                "civitai_model_id": ver.get("model_id") or sidecar.get("civitai_model_id"),
                "civitai_version_id": str(ver.get("id") or ""),
                "civitai_url": (
                    f"https://civitai.com/models/{ver['model_id']}"
                    if ver.get("model_id")
                    else sidecar.get("civitai_url", "")
                ),
                "base_model": ver.get("base_model") or sidecar.get("base_model") or "",
                "trigger_words": ver.get("trained_words") or sidecar.get("trigger_words") or [],
                "sha256": sha,
                "category": category,
                "updated_at": _now_iso(),
            }
        )

        # Cache first preview image if we don't have one yet
        if not _find_preview_for(target) and ver.get("images"):
            saved_prev = fetch_and_cache_thumbnail(
                ver["images"][0]["url"],
                dest_path=Path(f"{target}.preview.jpg"),
            )
            if saved_prev:
                sidecar["preview_file"] = saved_prev.name

        write_sidecar(target, sidecar)
        return {"ok": True, "sha256": sha, "metadata": sidecar}

    def get_lora_sidecar_index(self) -> dict[str, dict[str, Any]]:
        """Fast index of local LoRAs -> saved trigger words & recommended weight for Generate."""
        loras_dir = get_category_dir("loras")
        index: dict[str, dict[str, Any]] = {}
        if not loras_dir.exists():
            return index
        for p in loras_dir.iterdir():
            if not p.is_file() or p.name.startswith("."):
                continue
            if p.name.endswith(".plinth.json") or ".preview." in p.name.lower():
                continue
            if p.suffix.lower() not in ALLOWED_MODEL_EXTENSIONS:
                continue
            sidecar = read_sidecar(p)
            triggers = sidecar.get("trigger_words") if isinstance(sidecar.get("trigger_words"), list) else []
            triggers = [str(w).strip() for w in triggers if str(w).strip()]
            rec_weight = sidecar.get("recommended_weight")
            info = {
                "filename": p.name,
                "stem": p.stem,
                "path": str(p),
                "trigger_words": triggers,
                "recommended_weight": rec_weight,
                "base_model": sidecar.get("base_model") or "",
                "civitai_url": sidecar.get("civitai_url") or "",
            }
            index[p.stem.lower()] = info
            index[p.name.lower()] = info
        return index


class _AuthRequiredError(RuntimeError):
    def __init__(self, message: str, needs_api_key: bool = True) -> None:
        super().__init__(message)
        self.needs_api_key = needs_api_key


class _FatalDownloadError(RuntimeError):
    pass


model_manager = ModelManager()
