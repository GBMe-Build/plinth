"""CivitAI public REST API browser, URL/ID lookup, and local thumbnail cache.

SECURITY:
- Reads the optional CivitAI API key strictly from in-memory SessionSecrets.
- Public searches and model lookups work WITHOUT an API key.
- Sends Authorization: Bearer ONLY to official CivitAI API hosts; never forwards
  the key to external image CDNs or redirects, and never logs keys or token query params.
"""

from __future__ import annotations

import hashlib
import html
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

import httpx

from app.config import get_paths
from app.state import session_secrets

CIVITAI_API_HOSTS = ("https://civitai.com", "https://civitai.red")
CIVITAI_ALLOWED_AUTH_HOSTS = {"civitai.com", "www.civitai.com", "civitai.red", "www.civitai.red"}
USER_AGENT = "Plinth/1.0 (+https://github.com/GBMe-Build/plinth)"

TEXT_ENCODER_NAME_RE = re.compile(
    r"(?:^|[_\-\s/])(?:clip[_\-\s]?[lg]|open[_\-\s]?clip|t5xxl|umt5|text[_\-\s]?encoder|te[12])(?:[_\-\s\./]|$)",
    re.IGNORECASE,
)

# Simple HTML tag stripper for creator descriptions so UI never renders raw untrusted HTML
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HTML_BR_RE = re.compile(r"<(?:/p|br\s*/?|/div|/li)>", re.IGNORECASE)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


CIVITAI_LEGAL_BLOCK_CODE = "civitai_unavailable_legal"
CIVITAI_LEGAL_BLOCK_MESSAGE = (
    "CivitAI is currently unavailable for legal or regional reasons (HTTP 451) from this pod/region. "
    "This restriction comes from CivitAI itself. You can use Browse Hugging Face, local upload, "
    "or Installed Models instead."
)


class CivitaiApiError(RuntimeError):
    """Raised when a CivitAI API request fails."""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
        needs_api_key: bool = False,
        error_code: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.needs_api_key = needs_api_key
        self.error_code = error_code


def civitai_legal_block_error() -> CivitaiApiError:
    """HTTP 451 from CivitAI: an external legal/regional restriction (never bypassed)."""
    return CivitaiApiError(
        CIVITAI_LEGAL_BLOCK_MESSAGE,
        status_code=451,
        needs_api_key=False,
        error_code=CIVITAI_LEGAL_BLOCK_CODE,
    )


def strip_html_to_text(raw_html: Optional[str], max_len: int = 2400) -> str:
    """Convert CivitAI HTML descriptions into clean plain text."""
    if not raw_html:
        return ""
    text = _HTML_BR_RE.sub("\n", str(raw_html))
    text = _HTML_TAG_RE.sub("", text)
    text = html.unescape(text)
    lines = [line.strip() for line in text.splitlines()]
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def parse_civitai_lookup(raw: str) -> Optional[dict[str, str]]:
    """Parse a CivitAI URL or numeric Model/Version ID.

    Returns:
      - {"kind": "model", "id": "<model_id>", "version_id": "<optional>"}
      - {"kind": "version", "id": "<version_id>"}
      - None if the input should be treated as a normal keyword search.
    """
    text = (raw or "").strip()
    if not text:
        return None

    # Explicit version prefix like "v:12345" or "version:12345"
    m_ver_prefix = re.fullmatch(r"(?:v|ver|version)\s*[:=#]\s*(\d+)", text, re.IGNORECASE)
    if m_ver_prefix:
        return {"kind": "version", "id": m_ver_prefix.group(1)}

    # Explicit model prefix like "m:12345" or "model:12345"
    m_mod_prefix = re.fullmatch(r"(?:m|model)\s*[:=#]\s*(\d+)", text, re.IGNORECASE)
    if m_mod_prefix:
        return {"kind": "model", "id": m_mod_prefix.group(1)}

    # Pure digits -> treat as Model ID
    if re.fullmatch(r"\d{3,10}", text):
        return {"kind": "model", "id": text}

    # CivitAI URLs
    if "civitai." in text.lower() or text.startswith("http://") or text.startswith("https://"):
        url_str = text if "://" in text else f"https://{text}"
        parsed = urlparse(url_str)
        host = (parsed.hostname or "").lower()
        if host.endswith("civitai.com") or host.endswith("civitai.red"):
            qs = parse_qs(parsed.query)
            version_id = ""
            if "modelVersionId" in qs and qs["modelVersionId"]:
                version_id = re.sub(r"[^0-9]", "", qs["modelVersionId"][0])

            # /api/download/models/{versionId}
            m_dl = re.search(r"/api/download/models/(\d+)", parsed.path)
            if m_dl:
                return {"kind": "version", "id": m_dl.group(1)}

            # /api/v1/model-versions/{versionId}
            m_v1v = re.search(r"/api/v1/model-versions/(\d+)", parsed.path)
            if m_v1v:
                return {"kind": "version", "id": m_v1v.group(1)}

            # /models/{modelId}/...
            m_mod = re.search(r"/models/(\d+)", parsed.path)
            if m_mod:
                res: dict[str, str] = {"kind": "model", "id": m_mod.group(1)}
                if version_id:
                    res["version_id"] = version_id
                return res

    return None


def infer_destination_folder(
    civitai_type: Optional[str],
    filename: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """Infer target local model folder from CivitAI type and filename/name hints."""
    ctype = (civitai_type or "").strip().lower()
    combined_name = f"{filename or ''} {model_name or ''}"

    if ctype in {"lora", "locon", "dora", "lycoris"}:
        return "loras"
    if ctype == "textualinversion":
        return "embeddings"
    if TEXT_ENCODER_NAME_RE.search(combined_name) and ctype not in {"lora", "locon", "dora"}:
        return "text_encoder"
    if ctype == "upscaler":
        return "upscalers"
    if ctype == "vae":
        return "vae"
    if ctype == "checkpoint":
        return "checkpoints"
    return "checkpoints"


def _normalize_file(f: dict[str, Any]) -> dict[str, Any]:
    hashes = f.get("hashes") or {}
    meta = f.get("metadata") or {}
    size_kb = float(f.get("sizeKB") or 0.0)
    return {
        "id": f.get("id"),
        "name": f.get("name") or "",
        "size_kb": size_kb,
        "size_bytes": int(size_kb * 1024),
        "primary": bool(f.get("primary")),
        "type": f.get("type") or "Model",
        "format": meta.get("format") or "",
        "fp": meta.get("fp") or "",
        "size_tag": meta.get("size") or "",
        "sha256": (hashes.get("SHA256") or "").lower(),
        "autov2": hashes.get("AutoV2") or "",
        "download_url": f.get("downloadUrl") or "",
        "pickle_scan": f.get("pickleScanResult") or "",
        "virus_scan": f.get("virusScanResult") or "",
    }


def _normalize_image(img: dict[str, Any]) -> dict[str, Any]:
    nsfw_level = img.get("nsfwLevel")
    nsfw_flag = bool(img.get("nsfw"))
    if isinstance(nsfw_level, (int, float)) and nsfw_level >= 4:
        nsfw_flag = True
    return {
        "url": img.get("url") or "",
        "nsfw": nsfw_flag,
        "nsfw_level": nsfw_level if isinstance(nsfw_level, (int, float)) else (8 if nsfw_flag else 1),
        "width": img.get("width") or 0,
        "height": img.get("height") or 0,
        "type": img.get("type") or "image",
    }


def _normalize_version(v: dict[str, Any], civitai_type: str = "", model_name: str = "") -> dict[str, Any]:
    raw_files = v.get("files") or []
    files = [_normalize_file(f) for f in raw_files if isinstance(f, dict)]
    # Sort primary file first, then SafeTensor files
    files.sort(key=lambda f: (not f["primary"], not f["name"].lower().endswith(".safetensors")))

    raw_images = v.get("images") or []
    images = [
        _normalize_image(img)
        for img in raw_images
        if isinstance(img, dict) and img.get("url") and (img.get("type") or "image") != "video"
    ]
    trained_words = [str(w).strip() for w in (v.get("trainedWords") or []) if str(w).strip()]
    primary_file = files[0] if files else None
    default_folder = infer_destination_folder(
        civitai_type,
        primary_file["name"] if primary_file else "",
        f"{model_name} {v.get('name') or ''}",
    )

    return {
        "id": v.get("id"),
        "model_id": v.get("modelId"),
        "name": v.get("name") or "",
        "base_model": v.get("baseModel") or "",
        "trained_words": trained_words,
        "description": strip_html_to_text(v.get("description"), max_len=1600),
        "published_at": v.get("publishedAt") or v.get("createdAt") or "",
        "download_url": v.get("downloadUrl") or "",
        "files": files,
        "images": images[:8],
        "default_folder": default_folder,
    }


def _normalize_model(m: dict[str, Any]) -> dict[str, Any]:
    model_id = m.get("id")
    model_name = m.get("name") or "Untitled Model"
    civitai_type = m.get("type") or "Checkpoint"
    creator = m.get("creator") or {}
    stats = m.get("stats") or {}
    raw_versions = m.get("modelVersions") or []
    versions = [
        _normalize_version(v, civitai_type=civitai_type, model_name=model_name)
        for v in raw_versions
        if isinstance(v, dict)
    ]

    primary_version = versions[0] if versions else None
    preview_url = ""
    preview_nsfw = bool(m.get("nsfw"))
    base_model = ""
    default_folder = infer_destination_folder(civitai_type, "", model_name)
    if primary_version:
        base_model = primary_version.get("base_model") or ""
        default_folder = primary_version.get("default_folder") or default_folder
        if primary_version.get("images"):
            preview_url = primary_version["images"][0]["url"]
            preview_nsfw = bool(primary_version["images"][0]["nsfw"]) or preview_nsfw

    return {
        "id": model_id,
        "name": model_name,
        "type": civitai_type,
        "nsfw": bool(m.get("nsfw")),
        "description": strip_html_to_text(m.get("description")),
        "creator": creator.get("username") or "Unknown",
        "tags": [str(t) for t in (m.get("tags") or [])[:12]],
        "url": f"https://civitai.com/models/{model_id}" if model_id else "",
        "base_model": base_model,
        "default_folder": default_folder,
        "preview_url": preview_url,
        "preview_nsfw": preview_nsfw,
        "stats": {
            "downloads": int(stats.get("downloadCount") or 0),
            "favorites": int(stats.get("favoriteCount") or stats.get("thumbsUpCount") or 0),
            "rating": float(stats.get("rating") or 0.0),
            "rating_count": int(stats.get("ratingCount") or 0),
        },
        "versions": versions,
    }


class CivitaiBrowserClient:
    """Hardened CivitAI REST API client with short search caching and retry/backoff."""

    def __init__(self, cache_ttl_seconds: float = 60.0) -> None:
        self._cache_ttl = cache_ttl_seconds
        self._cache_lock = threading.Lock()
        self._search_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        api_key = session_secrets.get_civitai_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _request_json(
        self,
        path: str,
        params: Optional[dict[str, Any]] = None,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        headers = self._build_headers()
        last_err: Optional[Exception] = None

        for host in CIVITAI_API_HOSTS:
            url = f"{host}{path}"
            for attempt in range(3):
                try:
                    with httpx.Client(timeout=timeout, follow_redirects=False) as client:
                        resp = client.get(url, params=params, headers=headers)

                    if resp.status_code in (401, 403):
                        has_key = session_secrets.has_civitai_key()
                        if not has_key:
                            raise CivitaiApiError(
                                "This CivitAI item requires an API key (gated, early-access, or NSFW). "
                                "Add your session API key and try again.",
                                status_code=resp.status_code,
                                needs_api_key=True,
                            )
                        raise CivitaiApiError(
                            f"CivitAI denied access (HTTP {resp.status_code}). Check your session API key.",
                            status_code=resp.status_code,
                            needs_api_key=False,
                        )

                    if resp.status_code == 451:
                        # Legal/regional restriction from CivitAI. Do not retry, do not fail over
                        # to the alternate host, and never echo the response body (may be HTML).
                        raise civitai_legal_block_error()

                    if resp.status_code == 404:
                        raise CivitaiApiError("Model or version not found on CivitAI.", status_code=404)

                    if resp.status_code == 429 or resp.status_code >= 500:
                        last_err = CivitaiApiError(
                            f"CivitAI returned HTTP {resp.status_code}.",
                            status_code=resp.status_code,
                        )
                        if attempt < 2:
                            time.sleep(min(0.4 * (2 ** attempt), 1.5))
                            continue
                        break

                    if resp.status_code >= 400:
                        raise CivitaiApiError(
                            f"CivitAI request failed (HTTP {resp.status_code}).",
                            status_code=resp.status_code,
                        )

                    ctype = (resp.headers.get("content-type") or "").lower()
                    if "json" not in ctype and resp.text.lstrip().startswith("<"):
                        raise CivitaiApiError(
                            "CivitAI returned an HTML page instead of JSON (possible maintenance or login wall).",
                            status_code=502,
                        )

                    data = resp.json()
                    if not isinstance(data, dict):
                        raise CivitaiApiError("Unexpected response format from CivitAI.", status_code=502)
                    return data

                except CivitaiApiError:
                    raise
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_err = exc
                    if attempt < 1:
                        time.sleep(0.3)
                        continue
                    break
                except Exception as exc:
                    last_err = exc
                    break

        if isinstance(last_err, CivitaiApiError):
            raise last_err
        raise CivitaiApiError(f"Could not reach CivitAI API: {last_err}", status_code=502)

    def search_models(
        self,
        *,
        query: str = "",
        types: Optional[list[str]] = None,
        base_models: Optional[list[str]] = None,
        sort: str = "Most Downloaded",
        period: str = "AllTime",
        nsfw: bool = False,
        limit: int = 20,
        page: Optional[int] = None,
        cursor: Optional[str] = None,
    ) -> dict[str, Any]:
        limit = max(1, min(int(limit), 50))
        params: dict[str, Any] = {
            "limit": limit,
            "sort": sort or "Most Downloaded",
            "nsfw": "true" if nsfw else "false",
        }
        clean_query = (query or "").strip()
        if clean_query:
            params["query"] = clean_query
        if period:
            params["period"] = period
        if types:
            clean_types = [t.strip() for t in types if t and t.strip()]
            if clean_types:
                params["types"] = clean_types
        if base_models:
            clean_bases = [b.strip() for b in base_models if b and b.strip()]
            if clean_bases:
                params["baseModels"] = clean_bases
        if cursor:
            params["cursor"] = cursor
        elif page and page > 1 and not clean_query:
            # CivitAI rejects page when query is set in some API versions; use cursor when searching.
            params["page"] = int(page)

        cache_key = repr((sorted(params.items()), session_secrets.has_civitai_key()))
        now = time.time()
        with self._cache_lock:
            cached = self._search_cache.get(cache_key)
            if cached and (now - cached[0]) < self._cache_ttl:
                return cached[1]

        raw = self._request_json("/api/v1/models", params=params)
        items = [_normalize_model(m) for m in (raw.get("items") or []) if isinstance(m, dict)]
        meta = raw.get("metadata") or {}
        result = {
            "items": items,
            "metadata": {
                "next_cursor": meta.get("nextCursor"),
                "next_page": meta.get("nextPage"),
                "current_page": meta.get("currentPage"),
                "page_size": meta.get("pageSize") or limit,
                "total_items": meta.get("totalItems"),
            },
            "has_civitai_key": session_secrets.has_civitai_key(),
        }

        with self._cache_lock:
            if len(self._search_cache) > 64:
                self._search_cache.clear()
            self._search_cache[cache_key] = (now, result)

        return result

    def get_model(self, model_id: str | int) -> dict[str, Any]:
        clean_id = re.sub(r"[^0-9]", "", str(model_id))
        if not clean_id:
            raise CivitaiApiError("Invalid CivitAI model ID.", status_code=400)
        raw = self._request_json(f"/api/v1/models/{clean_id}")
        return _normalize_model(raw)

    def get_version(self, version_id: str | int) -> dict[str, Any]:
        clean_id = re.sub(r"[^0-9]", "", str(version_id))
        if not clean_id:
            raise CivitaiApiError("Invalid CivitAI model version ID.", status_code=400)
        raw = self._request_json(f"/api/v1/model-versions/{clean_id}")
        model_info = raw.get("model") or {}
        ver = _normalize_version(
            raw,
            civitai_type=model_info.get("type") or "",
            model_name=model_info.get("name") or "",
        )
        ver["model_name"] = model_info.get("name") or ""
        ver["model_type"] = model_info.get("type") or ""
        ver["model_nsfw"] = bool(model_info.get("nsfw"))
        return ver

    def get_version_by_hash(self, sha256_hash: str) -> dict[str, Any]:
        clean_hash = re.sub(r"[^0-9a-fA-F]", "", str(sha256_hash)).upper()
        if len(clean_hash) < 8:
            raise CivitaiApiError("Invalid SHA256 hash.", status_code=400)
        raw = self._request_json(f"/api/v1/model-versions/by-hash/{clean_hash}")
        model_info = raw.get("model") or {}
        ver = _normalize_version(
            raw,
            civitai_type=model_info.get("type") or "",
            model_name=model_info.get("name") or "",
        )
        ver["model_name"] = model_info.get("name") or ""
        ver["model_type"] = model_info.get("type") or ""
        return ver

    def lookup(self, raw_input: str) -> dict[str, Any]:
        """Resolve a CivitAI URL or Model/Version ID into full normalized model detail."""
        parsed = parse_civitai_lookup(raw_input)
        if not parsed:
            raise CivitaiApiError("Could not parse a CivitAI model URL or ID.", status_code=400)

        if parsed["kind"] == "model":
            model = self.get_model(parsed["id"])
            if parsed.get("version_id"):
                model["selected_version_id"] = int(parsed["version_id"])
            return model

        # Version lookup -> fetch version, then parent model for full context
        ver = self.get_version(parsed["id"])
        parent_id = ver.get("model_id")
        if parent_id:
            model = self.get_model(parent_id)
            model["selected_version_id"] = ver["id"]
            return model

        # Fallback synthetic model wrapper
        return {
            "id": None,
            "name": ver.get("model_name") or ver.get("name") or f"Version {ver['id']}",
            "type": ver.get("model_type") or "Checkpoint",
            "nsfw": bool(ver.get("model_nsfw")),
            "description": ver.get("description") or "",
            "creator": "Unknown",
            "tags": [],
            "url": "",
            "base_model": ver.get("base_model") or "",
            "default_folder": ver.get("default_folder") or "checkpoints",
            "preview_url": ver["images"][0]["url"] if ver.get("images") else "",
            "preview_nsfw": bool(ver["images"][0]["nsfw"]) if ver.get("images") else False,
            "stats": {"downloads": 0, "favorites": 0, "rating": 0.0, "rating_count": 0},
            "versions": [ver],
            "selected_version_id": ver["id"],
        }


def _detect_image_extension(data: bytes, content_type: str = "") -> Optional[str]:
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    ct = (content_type or "").lower()
    if "jpeg" in ct or "jpg" in ct:
        return ".jpg"
    if "png" in ct:
        return ".png"
    if "webp" in ct:
        return ".webp"
    return None


def fetch_and_cache_thumbnail(
    image_url: str,
    dest_path: Optional[Path] = None,
    max_bytes: int = 5 * 1024 * 1024,
) -> Optional[Path]:
    """Download a preview image WITHOUT any CivitAI API key and cache it locally."""
    url = (image_url or "").strip()
    if not url or not url.startswith(("https://", "http://")):
        return None

    parsed = urlparse(url)
    if not parsed.hostname:
        return None

    cache_dir = get_paths()["civitai_cache"]
    cache_dir.mkdir(parents=True, exist_ok=True)

    if dest_path is None:
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:20]
        for ext in (".jpg", ".png", ".webp", ".gif"):
            existing = cache_dir / f"{digest}{ext}"
            if existing.exists() and existing.stat().st_size > 0:
                return existing

    try:
        # Never attach CivitAI Authorization header to image fetches
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": USER_AGENT})
        if resp.status_code != 200:
            return None
        content = resp.content
        if not content or len(content) > max_bytes:
            return None
        ext = _detect_image_extension(content, resp.headers.get("content-type") or "")
        if not ext:
            return None

        if dest_path is None:
            digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:20]
            target = cache_dir / f"{digest}{ext}"
        else:
            target = dest_path.with_suffix(ext)

        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_bytes(content)
        tmp.replace(target)
        return target
    except Exception:
        return None


civitai_browser = CivitaiBrowserClient()
