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

import contextvars
import functools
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
from urllib.parse import quote, unquote, urljoin, urlparse

import httpx

from app.config import get_paths
from app.services.civitai_browser import (
    CIVITAI_ALLOWED_AUTH_HOSTS,
    CIVITAI_API_HOSTS,
    CIVITAI_LEGAL_BLOCK_MESSAGE,
    USER_AGENT,
    civitai_browser,
    fetch_and_cache_thumbnail,
)
from app.services.safetensors_io import inspect_safetensors
from app.state import session_secrets
from app.services.download_security import (
    extract_url_credentials,
    is_safe_auth_url,
    redact_secrets,
    strip_url_credentials,
)


def _next_download_url(current_url: str, location: str) -> str:
    return strip_url_credentials(urljoin(current_url, location))


# Per-download credentials extracted from user-supplied URLs; never persisted.
_job_credentials: contextvars.ContextVar[Optional[dict[str, str]]] = contextvars.ContextVar(
    "plinth_download_credentials", default=None
)


def _current_civitai_key() -> Optional[str]:
    job_creds = _job_credentials.get() or {}
    if job_creds.get("civitai"):
        return job_creds["civitai"]
    return session_secrets.get_civitai_key()

def _isolate_download_credentials(fn):
    @functools.wraps(fn)
    def wrapper(self, job_id, *args, **kwargs):
        token = _job_credentials.set(None)
        try:
            return fn(self, job_id, *args, **kwargs)
        finally:
            _job_credentials.reset(token)
    return wrapper


VALID_CATEGORIES = ("checkpoints", "loras", "vae", "text_encoder", "embeddings", "upscalers")
CATEGORY_LABELS = {
    "checkpoints": "Checkpoints",
    "loras": "LoRAs",
    "vae": "VAEs",
    "text_encoder": "Text Encoders",
    "embeddings": "Embeddings",
    "upscalers": "Upscalers",
}

ALLOWED_MODEL_EXTENSIONS = {".safetensors", ".pt", ".bin"}
UPSCALER_MODEL_EXTENSIONS = {".safetensors", ".pth", ".pt"}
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


def allowed_extensions_for(category: str) -> set[str]:
    cat = (category or "").strip().lower()
    if cat == "upscalers":
        return set(UPSCALER_MODEL_EXTENSIONS)
    return set(ALLOWED_MODEL_EXTENSIONS)


CATEGORY_ALIASES = {
    "checkpoint": "checkpoints",
    "lora": "loras",
    "lycoris": "loras",
    "locon": "loras",
    "vaes": "vae",
    "text_encoders": "text_encoder",
    "textencoder": "text_encoder",
    "embedding": "embeddings",
    "upscaler": "upscalers",
}


def normalize_upload_category(category: str) -> str:
    """Lower-case an upload destination and map common singular/alias spellings."""
    cat = (category or "").strip().lower()
    return CATEGORY_ALIASES.get(cat, cat)


def detect_safetensors_category(path: Path, filename: Optional[str] = None) -> Optional[str]:
    """Return the library category a .safetensors file clearly belongs to, or None.

    ``filename`` is the destination name; upload staging files are named ``<id>.part``,
    so the suffix check uses the destination name when given.

    Only confident header detections are returned (LoRA/LoKr/DoRA -> loras, standalone
    VAE -> vae, standalone CLIP-L/CLIP-G -> text_encoder, SDXL/SD1.5 checkpoint ->
    checkpoints). Unknown layouts (e.g. textual-inversion embeddings, upscalers) return
    None so the caller's chosen folder is kept.
    """
    if Path(filename or path.name).suffix.lower() != ".safetensors":
        return None
    try:
        info = inspect_safetensors(path)
    except Exception:
        return None
    arch = str(info.get("architecture") or "").strip().lower()
    if info.get("is_lora") or arch == "lora":
        return "loras"
    if arch == "vae":
        return "vae"
    if arch in {"te1", "te2"}:
        return "text_encoder"
    if arch in {"sdxl", "sd15"}:
        return "checkpoints"
    return None


def get_category_dir(category: str) -> Path:
    cat = (category or "").strip().lower()
    if cat not in VALID_CATEGORIES:
        raise ValueError(f"Unsupported model category: {category!r}")
    d = get_paths()[cat]
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_category_search_dirs(category: str) -> list[Path]:
    """Return primary and any legacy/alias directories for listing/finding local models."""
    cat = (category or "").strip().lower()
    primary = get_category_dir(cat)
    dirs = [primary]
    if cat == "upscalers":
        esrgan_dir = get_paths()["models"] / "ESRGAN"
        if esrgan_dir.resolve() != primary.resolve():
            dirs.append(esrgan_dir)
    return dirs


def resolve_safe_model_path(category: str, filename: str, *, search_aliases: bool = False) -> Path:
    """Resolve filename strictly inside the category's model directory (and alias dirs if requested)."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
        raise ValueError("Invalid model filename.")
    if filename.startswith("."):
        raise ValueError("Hidden files cannot be accessed.")
    base_dir = get_category_dir(category).resolve()
    target = (base_dir / filename).resolve()
    if target.parent != base_dir:
        raise ValueError("Path traversal rejected.")
    if search_aliases and not target.exists():
        for alias_dir in get_category_search_dirs(category)[1:]:
            if not alias_dir.is_dir():
                continue
            alias_resolved = alias_dir.resolve()
            cand = (alias_resolved / filename).resolve()
            if cand.parent != alias_resolved:
                raise ValueError("Path traversal rejected.")
            if cand.exists() and cand.is_file():
                return cand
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

    allowed_exts = allowed_extensions_for(category)
    if ext not in allowed_exts:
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
    return is_safe_auth_url(url, CIVITAI_ALLOWED_AUTH_HOSTS)


HUGGINGFACE_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co"}
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_HF_REV_RE = re.compile(r"^[A-Za-z0-9._/@+-]+$")


def _is_huggingface_host(url: str) -> bool:
    return is_safe_auth_url(url, HUGGINGFACE_HOSTS)


def normalize_huggingface_download(
    *,
    url: Optional[str] = None,
    repo_id: Optional[str] = None,
    filename: Optional[str] = None,
    revision: Optional[str] = None,
) -> dict[str, str]:
    """Validate and normalize a Hugging Face file URL or (repo_id, filename) into a canonical /resolve/ URL."""
    raw_url = (url or "").strip()
    if raw_url:
        parsed = urlparse(raw_url)
        if parsed.scheme.lower() != "https" or (parsed.hostname or "").lower() not in HUGGINGFACE_HOSTS:
            raise ValueError(
                "Only HTTPS Hugging Face URLs (https://huggingface.co/... or https://hf.co/...) are supported."
            )
        parts = [p for p in parsed.path.split("/") if p != ""]
        if any(p in (".", "..") or ".." in unquote(p) for p in parts):
            raise ValueError("Invalid path traversal in Hugging Face URL.")
        if len(parts) < 5:
            raise ValueError(
                "Hugging Face URL must point to a file (e.g. https://huggingface.co/owner/repo/blob/main/file.safetensors)."
            )
        owner, repo, mode, rev = parts[0], parts[1], parts[2].lower(), parts[3]
        if mode not in ("resolve", "blob", "raw"):
            raise ValueError(
                "Hugging Face URL must be a file /blob/ or /resolve/ link (not a repo homepage or tree URL)."
            )
        norm_repo = f"{owner}/{repo}"
        if not _HF_REPO_ID_RE.match(norm_repo):
            raise ValueError(f"Invalid Hugging Face repository ID: {norm_repo!r}.")
        if not _HF_REV_RE.match(rev) or ".." in rev:
            raise ValueError(f"Invalid Hugging Face revision: {rev!r}.")
        file_parts = parts[4:]
        decoded_parts = [unquote(seg) for seg in file_parts]
        if any(not seg or seg in (".", "..") or "/" in seg or "\\" in seg for seg in decoded_parts):
            raise ValueError("Invalid file path in Hugging Face URL.")
        encoded_path = "/".join(quote(seg, safe="") for seg in decoded_parts)
        return {
            "download_url": f"https://huggingface.co/{norm_repo}/resolve/{rev}/{encoded_path}",
            "repo_id": norm_repo,
            "revision": rev,
            "repo_path": "/".join(decoded_parts),
            "filename": decoded_parts[-1],
        }

    norm_repo = (repo_id or "").strip().strip("/")
    raw_file = (filename or "").strip().lstrip("/")
    rev = (revision or "main").strip() or "main"
    if not norm_repo or not raw_file:
        raise ValueError("Provide either a Hugging Face file URL, or both Repo ID (owner/repo) and Filename.")
    if not _HF_REPO_ID_RE.match(norm_repo):
        raise ValueError(f"Invalid Hugging Face repository ID: {norm_repo!r}. Expected 'owner/repo'.")
    if not _HF_REV_RE.match(rev) or ".." in rev:
        raise ValueError(f"Invalid Hugging Face revision: {rev!r}.")
    file_parts = [p for p in raw_file.split("/") if p != ""]
    if not file_parts or any(p in (".", "..") or "\\" in p for p in file_parts):
        raise ValueError(f"Invalid file path inside repository: {raw_file!r}.")
    encoded_path = "/".join(quote(seg, safe="") for seg in file_parts)
    return {
        "download_url": f"https://huggingface.co/{norm_repo}/resolve/{rev}/{encoded_path}",
        "repo_id": norm_repo,
        "revision": rev,
        "repo_path": "/".join(file_parts),
        "filename": file_parts[-1],
    }


RECOMMENDED_UPSCALERS: list[dict[str, Any]] = [
    {
        "id": "4x-realwebphoto-v4-dat2",
        "name": "4x-RealWebPhoto v4 (DAT2)",
        "description": "Recommended default for real & web photography — crisp, natural skin and detail without plastic smoothing.",
        "repo_id": "Phips/4xRealWebPhoto_v4_dat2",
        "filename": "4xRealWebPhoto_v4_dat2.safetensors",
        "download_url": "https://huggingface.co/Phips/4xRealWebPhoto_v4_dat2/resolve/main/4xRealWebPhoto_v4_dat2.safetensors",
        "size_bytes": 139792588,
        "architecture": "DAT2",
        "scale": 4,
        "recommended_default": True,
    },
    {
        "id": "4x-nomos2-hq-dat2",
        "name": "4x-Nomos2 HQ (DAT2)",
        "description": "High-fidelity DAT2 transformer for clean photos and AI generations with fine organic texture.",
        "repo_id": "Phips/4xNomos2_hq_dat2",
        "filename": "4xNomos2_hq_dat2.safetensors",
        "download_url": "https://huggingface.co/Phips/4xNomos2_hq_dat2/resolve/main/4xNomos2_hq_dat2.safetensors",
        "size_bytes": 139792588,
        "architecture": "DAT2",
        "scale": 4,
        "recommended_default": False,
    },
    {
        "id": "4x-nomoswebphoto-realplksr",
        "name": "4x-NomosWebPhoto (RealPLKSR)",
        "description": "Fast, lightweight high-fidelity photo upscaler — great speed/quality balance.",
        "repo_id": "Phips/4xNomosWebPhoto_RealPLKSR",
        "filename": "4xNomosWebPhoto_RealPLKSR.safetensors",
        "download_url": "https://huggingface.co/Phips/4xNomosWebPhoto_RealPLKSR/resolve/main/4xNomosWebPhoto_RealPLKSR.safetensors",
        "size_bytes": 29590440,
        "architecture": "RealPLKSR",
        "scale": 4,
        "recommended_default": False,
    },
    {
        "id": "real-hat-gan-srx4-sharper",
        "name": "Real_HAT_GAN_SRx4 (Sharper)",
        "description": "Heavy restoration Hybrid Attention Transformer (HAT) for recovering degraded photos.",
        "repo_id": "anchuang/Real_HAT_GAN_SRx4_sharper",
        "filename": "Real_HAT_GAN_sharper.pth",
        "download_url": "https://huggingface.co/anchuang/Real_HAT_GAN_SRx4_sharper/resolve/main/Real_HAT_GAN_sharper.pth",
        "size_bytes": 170277017,
        "architecture": "HAT",
        "scale": 4,
        "recommended_default": False,
    },
    {
        "id": "4x-nmkd-siax-200k",
        "name": "4x-NMKD-Siax (200k)",
        "description": "Classic balanced ESRGAN fallback with natural detail and no harsh over-sharpening.",
        "repo_id": "gemasai/4x_NMKD-Siax_200k",
        "filename": "4x_NMKD-Siax_200k.pth",
        "download_url": "https://huggingface.co/gemasai/4x_NMKD-Siax_200k/resolve/main/4x_NMKD-Siax_200k.pth",
        "size_bytes": 66957746,
        "architecture": "ESRGAN",
        "scale": 4,
        "recommended_default": False,
    },
    {
        "id": "4x-ultrasharp",
        "name": "4x-UltraSharp",
        "description": "Popular sharp ESRGAN fallback for crisp edges and general photography.",
        "repo_id": "Kim2091/UltraSharp",
        "filename": "4x-UltraSharp.pth",
        "download_url": "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth",
        "size_bytes": 66961958,
        "architecture": "ESRGAN",
        "scale": 4,
        "recommended_default": False,
    },
]


def get_recommended_upscalers() -> list[dict[str, Any]]:
    """Return the curated recommended upscaler catalog annotated with local installed status."""
    installed_map: dict[str, str] = {}
    for d in get_category_search_dirs("upscalers"):
        if not d.exists():
            continue
        for entry in d.iterdir():
            if entry.is_file():
                key = entry.name.lower()
                if key not in installed_map:
                    installed_map[key] = str(entry)

    items: list[dict[str, Any]] = []
    for entry in RECOMMENDED_UPSCALERS:
        item = dict(entry)
        found = installed_map.get(entry["filename"].lower())
        item["installed"] = bool(found)
        item["installed_path"] = found
        items.append(item)
    return items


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
            buf = fh.read(SHA256_CHUNK_BYTES)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


# ----------------------------------------------------------------------
# HIGH-SPEED MULTI-CONNECTION DOWNLOAD HELPERS
# ----------------------------------------------------------------------

DOWNLOAD_CHUNK_BYTES = 4 * 1024 * 1024
SHA256_CHUNK_BYTES = 8 * 1024 * 1024
PARALLEL_CONNECTIONS = 8
ARIA2_CONNECTIONS = 16
PARALLEL_MIN_BYTES = 8 * 1024 * 1024
PARALLEL_MIN_SEGMENT_BYTES = 1 * 1024 * 1024
PARALLEL_STATE_SUFFIX = ".plinth-ranges.json"
ARIA2_CONTROL_SUFFIX = ".aria2"
PROGRESS_REPORT_INTERVAL = 0.25

_ARIA2_PROGRESS_RE = re.compile(
    r"\[#[0-9a-fA-F]+\s+([0-9.]+)([KMGT]?)i?B/([0-9.]+)([KMGT]?)i?B\((\d+)%\)"
)
_SIZE_UNITS = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}


class _ParallelUnsupported(RuntimeError):
    """Raised when the server cannot serve byte ranges -> fall back to single stream."""


def _aria2_control_path(part_path: Path) -> Path:
    return Path(f"{part_path}{ARIA2_CONTROL_SUFFIX}")


def _parallel_state_path(part_path: Path) -> Path:
    return Path(f"{part_path}{PARALLEL_STATE_SUFFIX}")


def _unlink_quiet(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def cleanup_download_sidecars(part_path: Path) -> None:
    """Remove aria2 control file and Plinth parallel-range state for a .part file."""
    _unlink_quiet(_aria2_control_path(part_path))
    _unlink_quiet(_parallel_state_path(part_path))


def build_aria2_command(
    aria2_bin: str,
    final_url: str,
    dest_dir: Path,
    part_name: str,
    api_key: Optional[str] = None,
) -> list[str]:
    """Build the 16-connection aria2c command.

    aria2c forwards custom headers when it follows redirects, and command-line arguments
    are visible to other local processes. Never pass credentials to aria2c; authenticated
    downloads that remain on CivitAI use the built-in downloader instead.
    """
    cmd = [
        aria2_bin,
        "-x", str(ARIA2_CONNECTIONS),
        "-s", str(ARIA2_CONNECTIONS),
        "-k", "4M",
        "--continue=true",
        "--file-allocation=none",
        "--allow-overwrite=true",
        "--auto-file-renaming=false",
        "--max-tries=5",
        "--retry-wait=2",
        "--summary-interval=1",
        "--console-log-level=warn",
        "--enable-color=false",
        f"--user-agent={USER_AGENT}",
        f"--dir={dest_dir}",
        f"--out={part_name}",
    ]
    # api_key is retained for call compatibility and is intentionally never passed on.
    cmd.append("--")
    cmd.append(strip_url_credentials(final_url))
    return cmd


def parse_aria2_progress(text: str) -> Optional[tuple[int, int]]:
    """Parse the LAST aria2 readout -> (downloaded_bytes, total_bytes)."""
    matches = list(_ARIA2_PROGRESS_RE.finditer(text or ""))
    if not matches:
        return None
    m = matches[-1]
    try:
        done = int(float(m.group(1)) * _SIZE_UNITS.get(m.group(2).upper(), 1))
        total = int(float(m.group(3)) * _SIZE_UNITS.get(m.group(4).upper(), 1))
    except ValueError:
        return None
    return done, total


def _parse_content_range_total(value: Optional[str]) -> int:
    if not value:
        return 0
    m = re.search(r"/\s*(\d+)\s*$", value)
    return int(m.group(1)) if m else 0


def _parse_content_range_start(value: Optional[str]) -> Optional[int]:
    if not value:
        return None
    m = re.search(r"bytes\s+(\d+)\s*-", value, re.IGNORECASE)
    return int(m.group(1)) if m else None


def split_byte_ranges(start: int, end: int, segments: int = PARALLEL_CONNECTIONS) -> list[tuple[int, int]]:
    """Split inclusive byte range [start, end] into up to `segments` contiguous pieces."""
    length = end - start + 1
    if length <= 0:
        return []
    n = max(1, min(segments, length // PARALLEL_MIN_SEGMENT_BYTES or 1))
    base = length // n
    out: list[tuple[int, int]] = []
    cur = start
    for i in range(n):
        seg_len = base + (1 if i < (length % n) else 0)
        out.append((cur, cur + seg_len - 1))
        cur += seg_len
    return out


def _load_parallel_state(part_path: Path) -> Optional[dict[str, Any]]:
    sp = _parallel_state_path(part_path)
    if not sp.exists() or not part_path.exists():
        return None
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("segments"), list) and int(data.get("total") or 0) > 0:
            return data
    except Exception:
        pass
    return None


def _save_parallel_state(part_path: Path, state: dict[str, Any]) -> None:
    sp = _parallel_state_path(part_path)
    tmp = Path(f"{sp}.tmp")
    try:
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(sp)
    except OSError:
        pass


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    view = memoryview(data)
    while view:
        n = os.pwrite(fd, view, offset)
        if n <= 0:
            raise OSError("pwrite wrote 0 bytes")
        offset += n
        view = view[n:]



def _trigger_forge_refresh(category: str) -> None:
    """Best-effort refresh of Forge Neo's model cache when local models change."""
    base_url = os.environ.get("FORGE_BASE_URL", "http://127.0.0.1:7860").rstrip("/")
    endpoints = ["/sdapi/v1/refresh-checkpoints"]
    if category == "loras":
        endpoints = ["/sdapi/v1/refresh-loras"]
    elif category in ("vae", "text_encoder"):
        endpoints = ["/sdapi/v1/refresh-vae", "/sdapi/v1/refresh-checkpoints"]
    try:
        with httpx.Client(timeout=20.0) as client:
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
        self._hf_tokens: dict[str, str] = {}
        self._url_credentials: dict[str, dict[str, str]] = {}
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
            migrated = False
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
                            self._remember_url_credentials(item)
                            clean = self._sanitize_job(item)
                            if clean != item:
                                migrated = True
                            self._jobs[item["job_id"]] = clean
                except Exception:
                    pass
            if migrated:
                self._persist_state_locked()

    def _remember_url_credentials(self, job: dict[str, Any]) -> None:
        url = str(job.get("download_url") or "").strip()
        values = extract_url_credentials(url)
        if not values:
            return
        creds = self._url_credentials.setdefault(job["job_id"], {})
        creds["raw_" + str(len(creds))] = values[0]
        for i, extra in enumerate(values[1:], 1):
            creds["raw_" + str(len(creds)) + "_" + str(i)] = extra
        if _is_civitai_auth_host(url):
            creds.setdefault("civitai", values[0])
        elif _is_huggingface_host(url):
            creds.setdefault("hf", values[0])

    def _known_secrets(self, job_id: Optional[str] = None) -> list[str]:
        values = [session_secrets.get_civitai_key(), session_secrets.get_hf_token()]
        values.extend((_job_credentials.get() or {}).values())
        if job_id is not None:
            values.extend(self._url_credentials.get(job_id, {}).values())
            values.append(self._hf_tokens.get(job_id, ""))
        else:
            for creds in self._url_credentials.values():
                values.extend(creds.values())
            values.extend(self._hf_tokens.values())
        return [v for v in values if v]

    def _sanitize_job(self, job: dict[str, Any]) -> dict[str, Any]:
        clean = dict(job)
        for key in ("download_url", "civitai_url", "preview_url"):
            if isinstance(clean.get(key), str):
                clean[key] = strip_url_credentials(clean[key])
        secrets = self._known_secrets(str(job.get("job_id") or ""))
        for key in ("error", "fallback_reason"):
            if isinstance(clean.get(key), str) and clean[key]:
                clean[key] = redact_secrets(clean[key], secrets)
        return clean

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
            items = [self._sanitize_job(j) for j in items]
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
            job.update(self._sanitize_job(job))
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

    def _get_hf_token(self, job_id: str) -> str:
        with self._lock:
            tok = self._hf_tokens.get(job_id, "")
        if tok:
            return tok
        with self._lock:
            tok = self._url_credentials.get(job_id, {}).get("hf", "")
        if tok:
            return tok
        return (session_secrets.get_hf_token() or "").strip()

    def _auth_headers_for_url(self, job_id: str, url: str) -> dict[str, str]:
        """Build request headers, attaching host-scoped auth tokens only to their own hosts."""
        headers: dict[str, str] = {"User-Agent": USER_AGENT}
        if _is_civitai_auth_host(url):
            api_key = _current_civitai_key()
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
        elif _is_huggingface_host(url):
            hf_token = self._get_hf_token(job_id)
            if hf_token:
                headers["Authorization"] = f"Bearer {hf_token}"
        return headers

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
        source: str = "",
        hf_repo_id: str = "",
        hf_token: Optional[str] = None,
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
            "source": (source or "").strip(),
            "hf_repo_id": (hf_repo_id or "").strip(),
            "status": "queued",
            "downloaded_bytes": existing_bytes,
            "total_bytes": int(expected_size_bytes or 0),
            "percent": 0.0,
            "speed_mbps": 0.0,
            "eta_seconds": None,
            "download_engine": "",
            "fallback_reason": "",
            "needs_api_key": False,
            "sha256": "",
            "error": None,
            "created_at": now,
            "updated_at": now,
        }

        self._remember_url_credentials(job)
        job = self._sanitize_job(job)

        cancel_ev = threading.Event()
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_ev
            clean_hf_tok = (hf_token or "").strip()
            if clean_hf_tok:
                self._hf_tokens[job_id] = clean_hf_tok
            self._persist_state_locked()

        if run_sync:
            self._run_download_job(job_id)
            return self.get_download(job_id) or dict(job)

        t = threading.Thread(target=self._run_download_job, args=(job_id,), daemon=True)
        t.start()
        return dict(job)

    def start_huggingface_download(
        self,
        *,
        url: Optional[str] = None,
        repo_id: Optional[str] = None,
        filename: Optional[str] = None,
        revision: Optional[str] = None,
        category: str = "checkpoints",
        save_filename: Optional[str] = None,
        model_name: str = "",
        expected_size_bytes: int = 0,
        hf_token: Optional[str] = None,
        run_sync: bool = False,
    ) -> dict[str, Any]:
        cat = (category or "checkpoints").strip().lower()
        if cat not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid destination folder: {category!r}. Must be one of {', '.join(VALID_CATEGORIES)}."
            )
        norm = normalize_huggingface_download(
            url=url,
            repo_id=repo_id,
            filename=filename,
            revision=revision,
        )
        chosen_name = (save_filename or "").strip() or norm["filename"]
        return self.start_download(
            download_url=norm["download_url"],
            filename=chosen_name,
            category=cat,
            expected_size_bytes=int(expected_size_bytes or 0),
            model_name=(model_name or "").strip() or Path(chosen_name).stem,
            source="huggingface",
            hf_repo_id=norm["repo_id"],
            hf_token=hf_token,
            run_sync=run_sync,
        )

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
                cleanup_download_sidecars(part_path)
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
            self._hf_tokens.pop(job_id, None)
            self._url_credentials.pop(job_id, None)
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

    @_isolate_download_credentials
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
            with self._lock:
                creds = dict(self._url_credentials.get(job_id, {}))
            context_token = _job_credentials.set(creds)
            try:
                self._download_from_url(job_id, strip_url_credentials(url), cancel_ev)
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

        self._update_job(job_id, persist=True, status="downloading", error=None, needs_api_key=False)

        # Resume of a segmented partial (aria2 control file or parallel-range state):
        # the .part size is NOT a contiguous prefix, so never resume it with a sequential Range GET.
        aria2_resume = _aria2_control_path(part_path).exists() and part_path.exists()
        resume_state = _load_parallel_state(part_path)
        if aria2_resume or resume_state:
            target = self._resolve_download_target(
                job_id, start_url, cancel_ev, filename, part_path, dest_dir, cat
            )
            filename = target["filename"]
            part_path = target["part_path"]
            total_bytes = target["total_bytes"] or int(job.get("total_bytes") or 0)
            if resume_state and total_bytes and int(resume_state.get("total") or 0) != total_bytes:
                resume_state = None
                _unlink_quiet(part_path)
                cleanup_download_sidecars(part_path)
            if total_bytes >= PARALLEL_MIN_BYTES and (target["accept_ranges"] or aria2_resume):
                self._check_disk_space(dest_dir, total_bytes)
                ok = self._accelerated_download(
                    job_id,
                    target["final_url"],
                    part_path,
                    dest_dir,
                    total_bytes,
                    cancel_ev,
                    prefix_bytes=0,
                    resume_state=resume_state,
                    aria2_resume=aria2_resume,
                )
                if ok:
                    self._finalize_download(job_id, part_path, dest_dir, filename, cat, cancel_ev)
                    return
            else:
                _unlink_quiet(part_path)
                cleanup_download_sidecars(part_path)

        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        api_key = _current_civitai_key()
        current_url = strip_url_credentials(start_url)
        force_single = False

        with self._make_client() as client:
            # Manual redirect loop so we NEVER leak Authorization to cross-host CDNs
            for hop in range(MAX_REDIRECTS + 1):
                if cancel_ev.is_set():
                    raise InterruptedError("Cancelled")

                headers = self._auth_headers_for_url(job_id, current_url)
                if existing_bytes > 0:
                    headers["Range"] = f"bytes={existing_bytes}-"

                switch: Optional[dict[str, Any]] = None
                with client.stream("GET", current_url, headers=headers) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            raise _FatalDownloadError("Redirect response missing Location header.")
                        if hop == MAX_REDIRECTS:
                            raise _FatalDownloadError("Too many redirects while downloading.")
                        current_url = _next_download_url(current_url, location)
                        continue

                    if resp.status_code in (401, 403):
                        if _is_huggingface_host(current_url) or job.get("source") == "huggingface":
                            raise _AuthRequiredError(
                                f"Hugging Face denied access (HTTP {resp.status_code}). "
                                "This repository may be private or gated — provide an HF token or set HF_TOKEN.",
                                needs_api_key=False,
                            )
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
                        _unlink_quiet(part_path)
                        existing_bytes = 0
                        continue

                    if resp.status_code == 451:
                        # CivitAI legal/regional restriction: stop (no alternate-host retry), plain message.
                        raise _FatalDownloadError(CIVITAI_LEGAL_BLOCK_MESSAGE)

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
                    filename, part_path = self._refine_part_filename(
                        job_id, cd_name, filename, part_path, dest_dir, cat
                    )
                    if existing_bytes > 0 and not part_path.exists():
                        existing_bytes = 0

                    # Determine total size & resume mode
                    is_partial = resp.status_code == 206 and existing_bytes > 0
                    content_len_hdr = resp.headers.get("content-length")
                    content_len = int(content_len_hdr) if (content_len_hdr and content_len_hdr.isdigit()) else 0
                    if existing_bytes > 0 and resp.status_code == 200:
                        # Server ignored Range -> restart from scratch
                        existing_bytes = 0
                    if is_partial:
                        cr_total = _parse_content_range_total(resp.headers.get("content-range"))
                        total_bytes = cr_total or (existing_bytes + content_len if content_len > 0 else job.get("total_bytes", 0))
                        downloaded = existing_bytes
                        open_mode = "ab"
                    else:
                        total_bytes = content_len or job.get("total_bytes", 0)
                        downloaded = 0
                        open_mode = "wb"

                    # Disk space check against remaining bytes
                    remaining = max(0, total_bytes - downloaded) if total_bytes > 0 else 0
                    self._check_disk_space(dest_dir, remaining)

                    accept_ranges = (
                        resp.status_code == 206
                        or (resp.headers.get("accept-ranges") or "").strip().lower() == "bytes"
                    )
                    if not force_single and total_bytes >= PARALLEL_MIN_BYTES and accept_ranges and (total_bytes - downloaded) >= PARALLEL_MIN_BYTES:
                        # Large file + Range support -> hand off to multi-connection download.
                        # Close this stream without reading the body (no double download).
                        switch = {
                            "final_url": current_url,
                            "prefix": downloaded,
                        }
                    else:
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

                        self._update_job(job_id, download_engine="single_stream")
                        with part_path.open(open_mode) as fh:
                            for chunk in resp.iter_bytes(chunk_size=DOWNLOAD_CHUNK_BYTES):
                                if cancel_ev.is_set():
                                    raise InterruptedError("Cancelled")
                                if not chunk:
                                    continue
                                if not checked_magic:
                                    checked_magic = True
                                    if _looks_like_html_or_json(chunk):
                                        fh.close()
                                        _unlink_quiet(part_path)
                                        raise _FatalDownloadError(
                                            "Downloaded payload starts with HTML/JSON instead of model weights "
                                            "(possible CivitAI login wall). Partial file removed."
                                        )
                                fh.write(chunk)
                                downloaded += len(chunk)
                                bytes_since_start += len(chunk)

                                now_m = time.monotonic()
                                if (now_m - last_report) >= PROGRESS_REPORT_INTERVAL or (total_bytes > 0 and downloaded >= total_bytes):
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

                        self._finalize_download(job_id, part_path, dest_dir, filename, cat, cancel_ev)
                        return

                if switch is not None:
                    prefix = int(switch["prefix"])
                    # Validate magic bytes of a fresh download before committing to multi-connection
                    if prefix == 0:
                        self._probe_magic(switch["final_url"], cancel_ev)
                    elif not part_path.exists():
                        prefix = 0
                    ok = self._accelerated_download(
                        job_id,
                        switch["final_url"],
                        part_path,
                        dest_dir,
                        total_bytes,
                        cancel_ev,
                        prefix_bytes=prefix,
                        resume_state=None,
                        aria2_resume=False,
                    )
                    if ok:
                        self._finalize_download(job_id, part_path, dest_dir, filename, cat, cancel_ev)
                        return
                    # Parallel unsupported -> restart sequential single stream from scratch
                    force_single = True
                    existing_bytes = 0
                    continue

        raise _FatalDownloadError("Too many redirects while downloading.")

    def _probe_magic(self, final_url: str, cancel_ev: threading.Event) -> None:
        """Fetch the first bytes of the resolved URL and reject HTML/JSON login walls."""
        if cancel_ev.is_set():
            raise InterruptedError("Cancelled")
        api_key = _current_civitai_key()
        headers = {"User-Agent": USER_AGENT, "Range": "bytes=0-63"}
        if api_key and _is_civitai_auth_host(final_url):
            headers["Authorization"] = f"Bearer {api_key}"
        with self._make_client() as client:
            with client.stream("GET", final_url, headers=headers) as resp:
                if resp.status_code in (401, 403):
                    raise _AuthRequiredError(
                        f"Download host denied access (HTTP {resp.status_code}).",
                        needs_api_key=not api_key,
                    )
                if resp.status_code == 451:
                    raise _FatalDownloadError(CIVITAI_LEGAL_BLOCK_MESSAGE)
                if resp.status_code not in (200, 206):
                    return
                ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if any(ctype.startswith(blocked) for blocked in _BLOCKED_CONTENT_TYPES):
                    raise _FatalDownloadError(
                        f"Server returned {ctype!r} instead of a model binary "
                        "(possible CivitAI login wall or error page). Nothing was saved."
                    )
                first = b""
                for chunk in resp.iter_bytes(chunk_size=64):
                    first += chunk
                    if len(first) >= 64:
                        break
                if _looks_like_html_or_json(first):
                    raise _FatalDownloadError(
                        "Downloaded payload starts with HTML/JSON instead of model weights "
                        "(possible CivitAI login wall). Nothing was saved."
                    )

    # ------------------------------------------------------------------
    # MULTI-CONNECTION DOWNLOAD PATHS (aria2c / 8-thread Range)
    # ------------------------------------------------------------------

    def _aria2_available(self) -> Optional[str]:
        """Return aria2c path when usable. Mocked HTTP clients (tests) keep the Python path."""
        if self._http_client_factory is not None:
            return None
        if os.environ.get("PLINTH_DISABLE_ARIA2", "").strip().lower() in ("1", "true", "yes"):
            return None
        return shutil.which("aria2c")

    def _refine_part_filename(
        self,
        job_id: str,
        cd_name: Optional[str],
        filename: str,
        part_path: Path,
        dest_dir: Path,
        cat: str,
    ) -> tuple[str, Path]:
        if cd_name and filename.startswith("civitai_"):
            try:
                refined = sanitize_model_filename(cd_name, fallback_name=filename, category=cat)
            except ValueError as exc:
                raise _FatalDownloadError(str(exc)) from exc
            if refined != filename:
                new_part = dest_dir / f".{refined}.part"
                if not new_part.exists():
                    for src, dst in (
                        (part_path, new_part),
                        (_aria2_control_path(part_path), _aria2_control_path(new_part)),
                        (_parallel_state_path(part_path), _parallel_state_path(new_part)),
                    ):
                        if src.exists():
                            try:
                                src.replace(dst)
                            except OSError:
                                pass
                    filename = refined
                    part_path = new_part
                    self._update_job(
                        job_id,
                        filename=filename,
                        part_path=str(part_path),
                        final_path=str(dest_dir / filename),
                    )
        return filename, part_path

    def _check_disk_space(self, dest_dir: Path, remaining: int) -> None:
        if remaining <= 0:
            return
        free_bytes = shutil.disk_usage(dest_dir).free
        if free_bytes < (remaining + self._disk_headroom_bytes):
            raise _FatalDownloadError(
                f"Insufficient disk space: need {(remaining + self._disk_headroom_bytes) / (1024**3):.2f} GB "
                f"(including headroom), only {free_bytes / (1024**3):.2f} GB free."
            )

    def _resolve_download_target(
        self,
        job_id: str,
        start_url: str,
        cancel_ev: threading.Event,
        filename: str,
        part_path: Path,
        dest_dir: Path,
        cat: str,
    ) -> dict[str, Any]:
        """Resolve redirects manually (auth stripped cross-host) with a tiny Range probe.

        Returns final_url, filename, part_path, total_bytes, accept_ranges.
        Never opens a full download stream.
        """
        api_key = _current_civitai_key()
        current_url = strip_url_credentials(start_url)
        with self._make_client() as client:
            for hop in range(MAX_REDIRECTS + 1):
                if cancel_ev.is_set():
                    raise InterruptedError("Cancelled")
                headers = self._auth_headers_for_url(job_id, current_url)
                headers["Range"] = "bytes=0-63"
                with client.stream("GET", current_url, headers=headers) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            raise _FatalDownloadError("Redirect response missing Location header.")
                        if hop == MAX_REDIRECTS:
                            raise _FatalDownloadError("Too many redirects while downloading.")
                        current_url = _next_download_url(current_url, location)
                        continue
                    if resp.status_code in (401, 403):
                        job_snap = self.get_download(job_id) or {}
                        if _is_huggingface_host(current_url) or job_snap.get("source") == "huggingface":
                            raise _AuthRequiredError(
                                f"Hugging Face denied access (HTTP {resp.status_code}). "
                                "This repository may be private or gated — provide an HF token or set HF_TOKEN.",
                                needs_api_key=False,
                            )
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
                    if resp.status_code == 451:
                        # CivitAI legal/regional restriction: stop (no alternate-host retry), plain message.
                        raise _FatalDownloadError(CIVITAI_LEGAL_BLOCK_MESSAGE)

                    if resp.status_code not in (200, 206):
                        raise RuntimeError(f"HTTP {resp.status_code} while downloading model.")

                    ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                    if any(ctype.startswith(blocked) for blocked in _BLOCKED_CONTENT_TYPES):
                        raise _FatalDownloadError(
                            f"Server returned {ctype!r} instead of a model binary "
                            "(possible CivitAI login wall or error page). Nothing was saved."
                        )

                    first = b""
                    for chunk in resp.iter_bytes(chunk_size=64):
                        first += chunk
                        if len(first) >= 64:
                            break
                    if _looks_like_html_or_json(first):
                        raise _FatalDownloadError(
                            "Downloaded payload starts with HTML/JSON instead of model weights "
                            "(possible CivitAI login wall). Nothing was saved."
                        )

                    cd_name = parse_content_disposition_filename(resp.headers.get("content-disposition"))
                    filename, part_path = self._refine_part_filename(
                        job_id, cd_name, filename, part_path, dest_dir, cat
                    )

                    cl = resp.headers.get("content-length")
                    content_len = int(cl) if (cl and cl.isdigit()) else 0
                    if resp.status_code == 206:
                        total = _parse_content_range_total(resp.headers.get("content-range"))
                        accept_ranges = True
                    else:
                        total = content_len
                        accept_ranges = (resp.headers.get("accept-ranges") or "").strip().lower() == "bytes"
                    return {
                        "final_url": current_url,
                        "filename": filename,
                        "part_path": part_path,
                        "total_bytes": total,
                        "accept_ranges": accept_ranges,
                    }
        raise _FatalDownloadError("Too many redirects while downloading.")

    def _report_progress(
        self,
        job_id: str,
        downloaded: int,
        total_bytes: int,
        t_start: float,
        base_done: int,
    ) -> None:
        elapsed = max(0.001, time.monotonic() - t_start)
        speed_bps = max(0, downloaded - base_done) / elapsed
        pct = round((downloaded / total_bytes) * 100.0, 2) if total_bytes > 0 else 0.0
        eta = (
            round(max(0, total_bytes - downloaded) / speed_bps, 1)
            if (total_bytes > 0 and speed_bps > 0)
            else None
        )
        self._update_job(
            job_id,
            downloaded_bytes=downloaded,
            total_bytes=total_bytes,
            percent=min(pct, 99.9) if pct >= 100 else pct,
            speed_mbps=round(speed_bps / (1024 * 1024), 2),
            eta_seconds=eta,
        )

    def _download_with_aria2(
        self,
        job_id: str,
        aria2_bin: str,
        final_url: str,
        part_path: Path,
        dest_dir: Path,
        total_bytes: int,
        cancel_ev: threading.Event,
    ) -> None:
        import subprocess

        api_key = _current_civitai_key()
        if api_key and _is_civitai_auth_host(final_url):
            raise RuntimeError("Authenticated CivitAI downloads use the built-in downloader.")
        cmd = build_aria2_command(aria2_bin, final_url, dest_dir, part_path.name)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        tail: list[str] = []
        progress: dict[str, int] = {}

        def _reader() -> None:
            assert proc.stdout is not None
            buf = b""
            while True:
                chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
                if not chunk:
                    break
                buf += chunk
                parts = re.split(rb"[\r\n]", buf)
                buf = parts.pop()
                for line in parts:
                    text = line.decode("utf-8", "replace")
                    parsed = parse_aria2_progress(text)
                    if parsed:
                        progress["done"], progress["total"] = parsed
                    elif text.strip():
                        tail.append(redact_secrets(text.strip(), self._known_secrets(job_id)))
                        del tail[:-15]
                if buf:
                    # Only retain complete error lines, so a split credential cannot escape redaction.
                    parsed = parse_aria2_progress(buf.decode("utf-8", "replace"))
                    if parsed:
                        progress["done"], progress["total"] = parsed
            if buf.strip():
                text = buf.decode("utf-8", "replace")
                if not parse_aria2_progress(text):
                    tail.append(redact_secrets(text.strip(), self._known_secrets(job_id)))
                    del tail[:-15]

        reader = threading.Thread(target=_reader, daemon=True)
        reader.start()

        base_done = progress.get("done", 0)
        t_start = time.monotonic()
        try:
            while True:
                rc = proc.poll()
                if cancel_ev.is_set() and rc is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except Exception:
                        proc.kill()
                        proc.wait()
                    raise InterruptedError("Cancelled")
                if "done" in progress:
                    total = progress.get("total") or total_bytes
                    self._report_progress(job_id, progress["done"], total, t_start, base_done)
                if rc is not None:
                    break
                time.sleep(0.3)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            reader.join(timeout=5)

        if rc != 0:
            detail = " | ".join(tail[-4:])[:400]
            raise RuntimeError(f"aria2c exited with code {rc}{(': ' + detail) if detail else ''}")
        if not part_path.exists():
            raise RuntimeError("aria2c finished but the partial file is missing.")
        if total_bytes > 0 and part_path.stat().st_size != total_bytes:
            raise RuntimeError(
                f"aria2c finished with unexpected size {part_path.stat().st_size} (expected {total_bytes})."
            )
        _unlink_quiet(_aria2_control_path(part_path))

    def _fetch_range_segment(
        self,
        final_url: str,
        fd: int,
        seg: dict[str, int],
        stop_ev: threading.Event,
        cancel_ev: threading.Event,
        counter: dict[str, int],
        counter_lock: threading.Lock,
    ) -> None:
        api_key = _current_civitai_key()
        attempts = 0
        while True:
            if stop_ev.is_set() or cancel_ev.is_set():
                return
            pos = seg["start"] + seg["done"]
            if pos > seg["end"]:
                return
            try:
                current_url = final_url
                with self._make_client() as client:
                    completed_request = False
                    for hop in range(MAX_REDIRECTS + 1):
                        if stop_ev.is_set() or cancel_ev.is_set():
                            return
                        headers = {"User-Agent": USER_AGENT, "Range": f"bytes={pos}-{seg['end']}"}
                        if api_key and _is_civitai_auth_host(current_url):
                            headers["Authorization"] = f"Bearer {api_key}"
                        with client.stream("GET", current_url, headers=headers) as resp:
                            if resp.status_code in (301, 302, 303, 307, 308):
                                location = resp.headers.get("location")
                                if not location or hop == MAX_REDIRECTS:
                                    raise _ParallelUnsupported("Bad redirect during ranged download.")
                                current_url = _next_download_url(current_url, location)
                                continue
                            if resp.status_code in (401, 403):
                                raise _AuthRequiredError(
                                    f"Download host denied access (HTTP {resp.status_code}) during ranged download.",
                                    needs_api_key=not api_key,
                                )
                            if resp.status_code == 451:
                                raise _FatalDownloadError(CIVITAI_LEGAL_BLOCK_MESSAGE)
                            if resp.status_code != 206:
                                raise _ParallelUnsupported(
                                    f"Server did not honor Range requests (HTTP {resp.status_code})."
                                )
                            cr_start = _parse_content_range_start(resp.headers.get("content-range"))
                            if cr_start is not None and cr_start != pos:
                                raise _ParallelUnsupported("Server returned an unexpected byte range.")
                            for chunk in resp.iter_bytes(chunk_size=DOWNLOAD_CHUNK_BYTES):
                                if stop_ev.is_set() or cancel_ev.is_set():
                                    return
                                if not chunk:
                                    continue
                                remaining_in_seg = seg["end"] - (seg["start"] + seg["done"]) + 1
                                if len(chunk) > remaining_in_seg:
                                    chunk = chunk[:remaining_in_seg]
                                _pwrite_all(fd, chunk, seg["start"] + seg["done"])
                                seg["done"] += len(chunk)
                                with counter_lock:
                                    counter["done"] += len(chunk)
                                if seg["start"] + seg["done"] - 1 >= seg["end"]:
                                    break
                        completed_request = True
                        break
                    if not completed_request:
                        raise _ParallelUnsupported("Too many redirects during ranged download.")
                if seg["start"] + seg["done"] - 1 >= seg["end"]:
                    return
                raise RuntimeError("Range segment ended early.")
            except (_ParallelUnsupported, _AuthRequiredError, _FatalDownloadError):
                stop_ev.set()
                raise
            except Exception:
                attempts += 1
                if attempts >= 4:
                    stop_ev.set()
                    raise
                time.sleep(min(2.0 * attempts, 5.0))

    def _download_parallel_ranges(
        self,
        job_id: str,
        final_url: str,
        part_path: Path,
        total_bytes: int,
        cancel_ev: threading.Event,
        *,
        prefix_bytes: int = 0,
        resume_state: Optional[dict[str, Any]] = None,
    ) -> None:
        from concurrent.futures import ThreadPoolExecutor

        segments: list[dict[str, int]] = []
        if resume_state and int(resume_state.get("total") or 0) == total_bytes:
            for s in resume_state.get("segments") or []:
                try:
                    seg = {"start": int(s["start"]), "end": int(s["end"]), "done": int(s.get("done") or 0)}
                except Exception:
                    segments = []
                    break
                seg["done"] = max(0, min(seg["done"], seg["end"] - seg["start"] + 1))
                segments.append(seg)
        if not segments:
            prefix_bytes = max(0, min(prefix_bytes, total_bytes))
            segments = [{"start": 0, "end": total_bytes - 1, "done": prefix_bytes}] if prefix_bytes else []
            if prefix_bytes < total_bytes:
                segments += [
                    {"start": a, "end": b, "done": 0}
                    for a, b in split_byte_ranges(prefix_bytes, total_bytes - 1)
                ]

        state: dict[str, Any] = {"total": total_bytes, "segments": segments}
        already = sum(s["done"] for s in segments)
        counter = {"done": already}
        counter_lock = threading.Lock()
        stop_ev = threading.Event()

        if not part_path.exists():
            part_path.touch()
        _save_parallel_state(part_path, state)
        fd = os.open(str(part_path), os.O_RDWR | os.O_CREAT)
        t_start = time.monotonic()
        base_done = already
        self._report_progress(job_id, already, total_bytes, t_start, base_done)
        errors: list[BaseException] = []
        try:
            pending = [s for s in segments if s["start"] + s["done"] - 1 < s["end"]]
            with ThreadPoolExecutor(max_workers=PARALLEL_CONNECTIONS) as pool:
                futures = [
                    pool.submit(
                        contextvars.copy_context().run,
                        self._fetch_range_segment, final_url, fd, s, stop_ev, cancel_ev, counter, counter_lock
                    )
                    for s in pending
                ]
                last_save = time.monotonic()
                while True:
                    done_all = all(f.done() for f in futures)
                    with counter_lock:
                        done_now = counter["done"]
                    self._report_progress(job_id, done_now, total_bytes, t_start, base_done)
                    if time.monotonic() - last_save >= 1.0:
                        _save_parallel_state(part_path, state)
                        last_save = time.monotonic()
                    if done_all:
                        break
                    if cancel_ev.is_set():
                        stop_ev.set()
                    time.sleep(PROGRESS_REPORT_INTERVAL)
                for f in futures:
                    exc = f.exception()
                    if exc is not None:
                        errors.append(exc)
        finally:
            os.close(fd)
            _save_parallel_state(part_path, state)

        if cancel_ev.is_set():
            raise InterruptedError("Cancelled")
        if errors:
            for e in errors:
                if isinstance(e, (_ParallelUnsupported, _AuthRequiredError, _FatalDownloadError)):
                    raise e
            raise errors[0]
        size = part_path.stat().st_size if part_path.exists() else 0
        if size != total_bytes or any(s["start"] + s["done"] - 1 < s["end"] for s in segments):
            raise RuntimeError(f"Parallel download incomplete ({size}/{total_bytes} bytes).")

    def _finalize_download(
        self,
        job_id: str,
        part_path: Path,
        dest_dir: Path,
        filename: str,
        cat: str,
        cancel_ev: threading.Event,
    ) -> None:
        job = self.get_download(job_id) or {}
        # Stream finished -> verify & finalize
        self._update_job(job_id, status="verifying", speed_mbps=0.0, eta_seconds=0.0)
        cleanup_download_sidecars(part_path)

        if filename.lower().endswith(".safetensors"):
            ok_st, err_st = validate_safetensors_file(part_path)
            if not ok_st:
                _unlink_quiet(part_path)
                raise _FatalDownloadError(err_st)

        actual_sha = compute_sha256(part_path, cancel_event=cancel_ev)
        expected_sha = (job.get("expected_sha256") or "").strip().lower()
        if expected_sha and actual_sha != expected_sha:
            _unlink_quiet(part_path)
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

        with self._lock:
            self._hf_tokens.pop(job_id, None)
            self._url_credentials.pop(job_id, None)

                # Best-effort Forge refresh in background
        threading.Thread(target=_trigger_forge_refresh, args=(cat,), daemon=True).start()

    def _accelerated_download(
        self,
        job_id: str,
        final_url: str,
        part_path: Path,
        dest_dir: Path,
        total_bytes: int,
        cancel_ev: threading.Event,
        *,
        prefix_bytes: int,
        resume_state: Optional[dict[str, Any]],
        aria2_resume: bool,
    ) -> bool:
        """Try aria2c (16x) then 8-thread Range download. Returns True if the .part is complete."""
        aria2_bin = self._aria2_available()
        fallback_reason = ""
        protected_civitai = bool(_current_civitai_key() and _is_civitai_auth_host(final_url))
        if aria2_bin and protected_civitai:
            # Use the built-in downloader, which removes auth on every cross-host redirect.
            aria2_bin = None
        if aria2_bin and resume_state is None and (prefix_bytes == 0 or aria2_resume):
            try:
                self._update_job(job_id, download_engine="aria2c", fallback_reason="")
                self._download_with_aria2(
                    job_id, aria2_bin, final_url, part_path, dest_dir, total_bytes, cancel_ev
                )
                return True
            except (InterruptedError, _AuthRequiredError):
                raise
            except Exception as exc:
                if cancel_ev.is_set():
                    raise InterruptedError("Cancelled")
                safe_error = redact_secrets(str(exc), self._known_secrets(job_id))
                fallback_reason = f"aria2c failed ({safe_error[:160]}); using 8-thread fallback"
                print(f"[Plinth Download] {fallback_reason}", flush=True)
                # aria2 left a segmented partial that is unsafe for sequential resume
                _unlink_quiet(part_path)
                cleanup_download_sidecars(part_path)
                prefix_bytes = 0
                aria2_resume = False
        else:
            if not aria2_bin and protected_civitai:
                fallback_reason = ""
            elif not aria2_bin:
                fallback_reason = "aria2c not installed on pod"
            elif resume_state is not None:
                fallback_reason = "resuming 8-thread partial"
            if aria2_resume and not aria2_bin:
                # Segmented aria2 partial cannot be resumed sequentially
                _unlink_quiet(part_path)
                cleanup_download_sidecars(part_path)
                prefix_bytes = 0

        if cancel_ev.is_set():
            raise InterruptedError("Cancelled")
        try:
            self._update_job(job_id, download_engine="parallel_8", fallback_reason=fallback_reason)
            self._download_parallel_ranges(
                job_id,
                final_url,
                part_path,
                total_bytes,
                cancel_ev,
                prefix_bytes=prefix_bytes,
                resume_state=resume_state,
            )
            return True
        except (InterruptedError, _AuthRequiredError, _FatalDownloadError):
            raise
        except _ParallelUnsupported as exc:
            reason = f"parallel ranges unsupported ({str(exc)[:120]}); using single stream"
            print(f"[Plinth Download] {reason}", flush=True)
            self._update_job(job_id, download_engine="single_stream", fallback_reason=reason)
            _unlink_quiet(part_path)
            cleanup_download_sidecars(part_path)
            return False
        except Exception:
            if cancel_ev.is_set():
                raise InterruptedError("Cancelled")
            raise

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
            raw_triggers = info.get("trigger_words") or []
            embedded_triggers: list[str] = []
            for t in raw_triggers:
                if isinstance(t, dict):
                    word = str(t.get("tag") or t.get("word") or "").strip()
                    if word:
                        embedded_triggers.append(word)
                elif isinstance(t, str) and t.strip():
                    embedded_triggers.append(t.strip())
            result = {
                "architecture": info.get("architecture") or "",
                "sub_architecture": info.get("sub_architecture") or "",
                "model_family": info.get("model_family") or "",
                "kind": info.get("kind") or "",
                "embedded_triggers": embedded_triggers[:12],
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
            cat_allowed = allowed_extensions_for(cat)
            seen_names: set[str] = set()
            found_files: list[Path] = []
            for cat_dir in get_category_search_dirs(cat):
                if not cat_dir.is_dir():
                    continue
                for p in sorted(cat_dir.iterdir(), key=lambda x: x.name.lower()):
                    if not p.is_file() or p.name.startswith("."):
                        continue
                    if p.name.endswith(".plinth.json") or ".preview." in p.name.lower():
                        continue
                    if p.suffix.lower() not in cat_allowed and p.suffix.lower() != ".ckpt":
                        continue
                    key = p.name.lower()
                    if key in seen_names:
                        continue
                    seen_names.add(key)
                    found_files.append(p)
            for p in sorted(found_files, key=lambda x: x.name.lower()):
                counts[cat] += 1
                if cat not in cats:
                    continue

                sidecar = read_sidecar(p)
                inspected = self._inspect_lightweight(p)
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
                    "sub_architecture": inspected.get("sub_architecture") or "",
                    "model_family": inspected.get("model_family") or "",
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
        target = resolve_safe_model_path(category, filename, search_aliases=True)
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
        target = resolve_safe_model_path(category, filename, search_aliases=True)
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
        target = resolve_safe_model_path(category, filename, search_aliases=True)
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
        target = resolve_safe_model_path(category, filename, search_aliases=True)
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


# ----------------------------------------------------------------------
# CHUNKED LOCAL MODEL UPLOADS (large checkpoints / LoRAs)
# ----------------------------------------------------------------------
# Uploads are written sequentially into a hidden staging dir inside the
# destination category folder (same filesystem -> atomic os.replace on
# completion). Staging files start with "." so list_library never shows them.

UPLOAD_STAGING_DIRNAME = ".plinth_uploads"
UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024
UPLOAD_MAX_CHUNK_BYTES = 256 * 1024 * 1024
UPLOAD_STALE_SECONDS = 24 * 3600
UPLOAD_DISK_HEADROOM_BYTES = 512 * 1024 * 1024
_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class UploadConflictError(ValueError):
    """Upload state conflict (wrong offset, incomplete, destination exists)."""

    def __init__(self, message: str, *, received_bytes: Optional[int] = None, exists: bool = False) -> None:
        super().__init__(message)
        self.received_bytes = received_bytes
        self.exists = exists


class ChunkedUploadManager:
    def __init__(self) -> None:
        self._locks_guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    def _lock_for(self, upload_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._locks.get(upload_id)
            if lock is None:
                lock = threading.Lock()
                self._locks[upload_id] = lock
            return lock

    def _drop_lock(self, upload_id: str) -> None:
        with self._locks_guard:
            self._locks.pop(upload_id, None)

    @staticmethod
    def _staging_dir(category: str) -> Path:
        d = get_category_dir(category) / UPLOAD_STAGING_DIRNAME
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _paths(self, upload_id: str) -> tuple[Path, Path, dict[str, Any]]:
        if not _UPLOAD_ID_RE.match(upload_id or ""):
            raise ValueError("Invalid upload id.")
        for cat in VALID_CATEGORIES:
            staging = get_category_dir(cat) / UPLOAD_STAGING_DIRNAME
            meta_path = staging / f"{upload_id}.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise FileNotFoundError("Upload session metadata is unreadable.") from exc
                return staging / f"{upload_id}.part", meta_path, meta
        raise FileNotFoundError("Upload session not found (it may have expired or been cancelled).")

    def _cleanup_stale(self) -> None:
        cutoff = time.time() - UPLOAD_STALE_SECONDS
        for cat in VALID_CATEGORIES:
            staging = get_category_dir(cat) / UPLOAD_STAGING_DIRNAME
            if not staging.is_dir():
                continue
            for f in staging.iterdir():
                try:
                    if f.is_file() and f.stat().st_mtime < cutoff:
                        f.unlink()
                except OSError:
                    pass

    def init_upload(
        self,
        *,
        category: str,
        filename: str,
        size_bytes: int,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        cat = normalize_upload_category(category)
        dest_dir = get_category_dir(cat)  # validates category
        raw = (filename or "").replace("\\", "/").split("/")[-1].strip()
        if not raw:
            raise ValueError("Filename is required.")
        ext = Path(raw).suffix.lower()
        if ext in FORBIDDEN_EXTENSIONS:
            raise ValueError(f"Unsupported or unsafe model file extension: {ext}")
        allowed_exts = allowed_extensions_for(cat)
        if ext not in allowed_exts:
            raise ValueError(
                "Only " + ", ".join(sorted(allowed_exts)) + " model files can be uploaded."
            )
        safe_name = sanitize_model_filename(raw, category=cat)
        if safe_name.startswith("."):
            raise ValueError("Invalid model filename.")
        size_bytes = int(size_bytes or 0)
        if size_bytes <= 0:
            raise ValueError("File size must be greater than zero.")

        dest = resolve_safe_model_path(cat, safe_name)
        if dest.exists() and not overwrite:
            raise UploadConflictError(
                f"{safe_name} already exists in {cat}. Confirm overwrite to replace it.", exists=True
            )

        free_bytes = shutil.disk_usage(dest_dir).free
        if free_bytes < size_bytes + UPLOAD_DISK_HEADROOM_BYTES:
            raise ValueError(
                f"Not enough free disk space: need {size_bytes / (1024**3):.2f} GB (+ headroom), "
                f"only {free_bytes / (1024**3):.2f} GB free."
            )

        self._cleanup_stale()
        upload_id = uuid.uuid4().hex
        staging = self._staging_dir(cat)
        meta = {
            "upload_id": upload_id,
            "category": cat,
            "filename": safe_name,
            "size_bytes": size_bytes,
            "overwrite": bool(overwrite),
            "created_at": time.time(),
        }
        (staging / f"{upload_id}.part").touch()
        tmp_meta = staging / f"{upload_id}.json.tmp"
        tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp_meta, staging / f"{upload_id}.json")
        return {
            "upload_id": upload_id,
            "category": cat,
            "filename": safe_name,
            "size_bytes": size_bytes,
            "chunk_size": UPLOAD_CHUNK_BYTES,
            "received_bytes": 0,
        }

    def status(self, upload_id: str) -> dict[str, Any]:
        with self._lock_for(upload_id):
            part, _meta_path, meta = self._paths(upload_id)
            received = part.stat().st_size if part.exists() else 0
            return {**meta, "received_bytes": received, "chunk_size": UPLOAD_CHUNK_BYTES}

    def begin_chunk(self, upload_id: str, offset: int) -> "_ChunkWriter":
        """Open a writer that appends one chunk at ``offset`` (== bytes already received).

        Blocks are written to disk as they arrive (bounded memory). Call finish() after the
        last block; on any error/abort the partial chunk is truncated away so the client can retry.
        """
        lock = self._lock_for(upload_id)
        lock.acquire()
        try:
            part, _meta_path, meta = self._paths(upload_id)
            received = part.stat().st_size if part.exists() else 0
            if int(offset) != received:
                raise UploadConflictError(
                    f"Offset mismatch: expected {received}, got {offset}.", received_bytes=received
                )
            fh = part.open("ab")
        except BaseException:
            lock.release()
            raise
        return _ChunkWriter(self, upload_id, lock, part, fh, received, int(meta["size_bytes"]))

    def write_chunk(self, upload_id: str, offset: int, blocks: Any) -> dict[str, Any]:
        """Append an iterable of byte blocks at offset (must equal bytes already received)."""
        writer = self.begin_chunk(upload_id, offset)
        try:
            for block in blocks:
                writer.write(block)
        except BaseException:
            writer.abort()
            raise
        return writer.finish()

    def complete(self, upload_id: str, overwrite: Optional[bool] = None) -> dict[str, Any]:
        with self._lock_for(upload_id):
            part, meta_path, meta = self._paths(upload_id)
            received = part.stat().st_size if part.exists() else 0
            total = int(meta["size_bytes"])
            if received != total:
                raise UploadConflictError(
                    f"Upload incomplete: received {received} of {total} bytes.", received_bytes=received
                )
            requested_cat = str(meta["category"])
            cat = requested_cat
            safe_name = str(meta["filename"])
            allow_overwrite = bool(meta.get("overwrite")) if overwrite is None else bool(overwrite)
            if Path(safe_name).suffix.lower() == ".safetensors":
                ok, reason = validate_safetensors_file(part)
                if not ok:
                    self._remove(part, meta_path)
                    raise ValueError(f"Uploaded file rejected: {reason}")
                # Route by what the file actually is: a LoRA uploaded while the destination
                # picker still says "checkpoints" belongs in models/loras, not checkpoints.
                detected = detect_safetensors_category(part, safe_name)
                if detected and detected != requested_cat:
                    cat = detected
                    safe_name = sanitize_model_filename(safe_name, category=cat)
            dest = resolve_safe_model_path(cat, safe_name)
            if dest.exists() and not allow_overwrite:
                where = cat if cat == requested_cat else f"{cat} (detected as {CATEGORY_LABELS.get(cat, cat)})"
                raise UploadConflictError(
                    f"{safe_name} already exists in {where}. Confirm overwrite to replace it.",
                    exists=True,
                )
            os.replace(part, dest)
            meta_path.unlink(missing_ok=True)
        self._drop_lock(upload_id)
        st = dest.stat()
        return {
            "ok": True,
            "category": cat,
            "requested_category": requested_cat,
            "rerouted": cat != requested_cat,
            "filename": safe_name,
            "path": str(dest),
            "size_bytes": st.st_size,
        }

    @staticmethod
    def _remove(*paths: Path) -> None:
        for p in paths:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    def cancel(self, upload_id: str) -> dict[str, Any]:
        with self._lock_for(upload_id):
            part, meta_path, _meta = self._paths(upload_id)
            self._remove(part, meta_path)
        self._drop_lock(upload_id)
        return {"ok": True, "upload_id": upload_id}


class _ChunkWriter:
    def __init__(self, mgr: ChunkedUploadManager, upload_id: str, lock: threading.Lock, part: Path,
                 fh: Any, received: int, total: int) -> None:
        self._mgr = mgr
        self.upload_id = upload_id
        self._lock = lock
        self._part = part
        self._fh = fh
        self._received = received
        self._total = total
        self._written = 0
        self._closed = False

    def write(self, block: bytes) -> None:
        if not block:
            return
        if self._written + len(block) > UPLOAD_MAX_CHUNK_BYTES:
            raise ValueError("Chunk exceeds the maximum allowed chunk size.")
        if self._received + self._written + len(block) > self._total:
            raise ValueError("Chunk writes past the declared file size.")
        self._fh.write(block)
        self._written += len(block)

    def _rollback(self) -> None:
        try:
            self._fh.close()
        except OSError:
            pass
        try:
            with self._part.open("r+b") as fh:
                fh.truncate(self._received)
        except OSError:
            pass

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._rollback()
        self._lock.release()

    def finish(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("Chunk writer already closed.")
        self._closed = True
        try:
            self._fh.flush()
            self._fh.close()
            try:
                os.utime(self._part)
            except OSError:
                pass
        finally:
            self._lock.release()
        return {
            "upload_id": self.upload_id,
            "received_bytes": self._received + self._written,
            "size_bytes": self._total,
        }



chunked_upload_manager = ChunkedUploadManager()

