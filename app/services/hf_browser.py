"""Hugging Face Hub Browser for Plinth Models tab.

Provides:
- Single-call search proxy (GET /api/huggingface/search) with anti-noise post-filtering,
  family/compatibility badges, and zero-extra-request preview image detection.
- Direct repo_id / HF URL lookup (lookup_match).
- Model detail & tree inspection (GET /api/huggingface/models/{repo_id}) with exact file
  sizes (lfs.size / size), best-file ranking, category inference, trigger words, and
  optional README image fallback.

SECURITY:
Reads the optional Hugging Face token strictly from in-memory SessionSecrets (or HF_TOKEN /
HUGGINGFACE_HUB_TOKEN env vars), attaches it ONLY to huggingface.co hosts, and never logs
or persists it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, quote, urlparse

import httpx

from app.state import session_secrets

HF_API_BASE = "https://huggingface.co/api"
HF_WEB_BASE = "https://huggingface.co"
HF_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co"}
USER_AGENT = "Plinth-Studio/1.0"

EXPAND_FIELDS = [
    "author",
    "downloads",
    "likes",
    "gated",
    "tags",
    "pipeline_tag",
    "siblings",
    "cardData",
    "lastModified",
]

VALID_SORTS = {"downloads", "likes", "createdAt", "lastModified"}

# Non-SDXL / LLM / incompatible runtime families excluded unless explicitly queried or chosen in base filter
EXCLUDED_FAMILY_TOKENS = (
    "flux",
    "sd3",
    "wan",
    "hunyuan",
    "cogvideo",
    "qwen",
    "kolors",
    "auraflow",
    "pixart",
    "gguf",
    "text-generation",
    "ltx-video",
    "ltx-",
    "mochi",
    "cosmos",
    "chroma",
    "hidream",
    "onnx",
    "coreml",
    "litert",
    "webnn",
    "mlx-community",
)

# Sharded diffusers subfolders (require root single-file unless standalone VAE)
DIFFUSERS_SUBFOLDERS = (
    "unet/",
    "transformer/",
    "text_encoder/",
    "text_encoder_2/",
    "text_encoder_3/",
    "vae/",
    "safety_checker/",
    "feature_extractor/",
    "scheduler/",
    "tokenizer/",
    "tokenizer_2/",
)

SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.safetensors$", re.IGNORECASE)
EXCLUDED_WEIGHT_EXTS = {".ckpt", ".pickle", ".pkl", ".onnx", ".gguf", ".msgpack", ".h5", ".ot", ".bin"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
BADGE_HOST_FRAGMENTS = (
    "shields.io",
    "badgen.net",
    "badge.svg",
    "huggingface.co/datasets/huggingface/badges",
    "img.shields.io",
    "colab.research.google.com/assets/colab-badge",
    "visitor-badge",
)

REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")

NOISY_TAG_PREFIXES = (
    "license:",
    "region:",
    "arxiv:",
    "base_model:",
    "diffusers:",
    "dataset:",
    "doi:",
)
NOISY_EXACT_TAGS = {
    "safetensors",
    "diffusers",
    "text-to-image",
    "endpoints_compatible",
    "autotrain_compatible",
    "en",
    "pytorch",
    "transformers",
    "tensorboard",
    "has_space",
    "custom_code",
}


class HuggingFaceApiError(RuntimeError):
    """Raised when the Hugging Face Hub API returns an error or cannot be reached."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def parse_hf_lookup(query: str) -> Optional[str]:
    """If query is a Hugging Face repo URL or owner/repo string, return normalized owner/repo."""
    raw = (query or "").strip()
    if not raw or " " in raw:
        return None

    # Full URL: https://huggingface.co/owner/repo[/...] or https://hf.co/owner/repo[/...]
    if raw.startswith("http://") or raw.startswith("https://"):
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        if host not in HF_HOSTS:
            return None
        parts = [p for p in parsed.path.split("/") if p]
        if not parts:
            return None
        if parts[0] in ("datasets", "spaces"):
            return None
        if parts[0] == "models":
            parts = parts[1:]
        if len(parts) < 2:
            return None
        candidate = f"{parts[0]}/{parts[1]}"
        return candidate if REPO_ID_RE.match(candidate) else None

    # Bare owner/repo
    if REPO_ID_RE.match(raw):
        return raw
    return None


def _encode_hf_path(path: str) -> str:
    return "/".join(quote(seg, safe="") for seg in path.lstrip("/").split("/") if seg)


def _hf_resolve_url(repo_id: str, file_path: str, revision: str = "main") -> str:
    return f"{HF_WEB_BASE}/{repo_id}/resolve/{quote(revision, safe='')}/{_encode_hf_path(file_path)}"


def _extract_next_cursor(link_header: Optional[str]) -> Optional[str]:
    """Parse Hugging Face Link: <...cursor=XYZ>; rel="next" header."""
    if not link_header:
        return None
    for part in link_header.split(","):
        if 'rel="next"' in part or "rel=next" in part:
            m = re.search(r"<([^>]+)>", part)
            if m:
                qs = parse_qs(urlparse(m.group(1)).query)
                cur = qs.get("cursor")
                if cur and cur[0]:
                    return cur[0]
    return None


def _is_upscaler_repo(repo_id: str, tags: list[str], siblings: list[str], hint_type: str = "") -> bool:
    if hint_type.lower() == "upscaler":
        return True
    hay = f"{repo_id} {' '.join(tags)}".lower()
    if any(k in hay for k in ("upscal", "esrgan", "super-resolution", "ultrasharp", "dat2", "realplksr", "swinir", "nmkd", "nomos", "hat_gan", "4x-")):
        return True
    if any(f.lower().endswith(".pth") and ("4x" in f.lower() or "esrgan" in f.lower() or "upscal" in f.lower()) for f in siblings):
        return True
    return False


def infer_category(
    repo_id: str,
    tags: list[str],
    siblings: list[str],
    pipeline_tag: str = "",
    hint_type: str = "",
) -> str:
    """Infer Plinth destination category: upscalers | vae | embeddings | text_encoder | loras | checkpoints."""
    hint = (hint_type or "").strip().lower()
    if hint == "upscaler":
        return "upscalers"
    if hint == "vae":
        return "vae"
    if hint in ("embedding", "textualinversion", "embedding (ti)"):
        return "embeddings"
    if hint in ("text encoder", "text_encoder"):
        return "text_encoder"
    if hint == "lora":
        return "loras"

    rid = repo_id.lower()
    tag_set = {t.lower() for t in tags}
    hay = f"{rid} {' '.join(tag_set)}"

    if _is_upscaler_repo(repo_id, tags, siblings):
        return "upscalers"
    if "textual-inversion" in tag_set or "embedding" in rid or "ti-" in rid:
        return "embeddings"
    if any(k in rid for k in ("vae", "-vae", "_vae")) and not any(k in rid for k in ("lora", "checkpoint", "xl-base")):
        return "vae"
    if any(k in rid for k in ("clip_l", "clip_g", "clip-l", "clip-g", "openclip", "text_encoder", "text-encoder", "t5xxl")):
        return "text_encoder"
    if "lora" in tag_set or "lora" in rid or any("lora" in f.lower() for f in siblings if f.lower().endswith(".safetensors")):
        return "loras"
    if hint == "checkpoint":
        return "checkpoints"
    return "checkpoints"


def category_to_type_label(category: str) -> str:
    return {
        "checkpoints": "Checkpoint",
        "loras": "LoRA",
        "vae": "VAE",
        "upscalers": "Upscaler",
        "embeddings": "Embedding",
        "text_encoder": "Text Encoder",
    }.get(category, "Model")


def infer_base_badge(
    repo_id: str,
    tags: list[str],
    card_data: dict[str, Any],
    category: str,
    siblings: list[str],
) -> str:
    """Return a compact family/compatibility badge for the card and modal."""
    base_raw = str(card_data.get("base_model") or "")
    hay = f"{repo_id} {base_raw} {' '.join(tags)} {' '.join(siblings[:8])}".lower()

    if category == "upscalers":
        if "dat2" in hay or "_dat" in hay:
            return "Upscaler · DAT2"
        if "realplksr" in hay or "plksr" in hay:
            return "Upscaler · RealPLKSR"
        if "hat" in hay and ("sr" in hay or "gan" in hay or "4x" in hay):
            return "Upscaler · HAT"
        if "swinir" in hay:
            return "Upscaler · SwinIR"
        if "esrgan" in hay or "rrdb" in hay or "ultrasharp" in hay or "siax" in hay:
            return "Upscaler · ESRGAN"
        return "Upscaler"

    from app.services.safetensors_io import detect_model_family

    det = detect_model_family(
        filename=hay,
        metadata={"base_model": base_raw} if base_raw else None,
    )
    fam = det.get("family", "")
    badge_map = {
        "pony": "Pony",
        "illustrious": "Illustrious",
        "flux_dit": "Flux.1 D",
        "sd3": "SD 3",
        "sd15": "SD 1.5",
        "sdxl": "SDXL",
    }
    if det.get("source") != "default" and fam in badge_map:
        return badge_map[fam]
    if "xl" in repo_id.lower():
        return "SDXL"
    return "SDXL" if category in ("checkpoints", "loras", "vae") else ""


def _is_excluded_family(
    repo_id: str,
    tags: list[str],
    pipeline_tag: str,
    card_data: dict[str, Any],
    *,
    requested_base: str = "",
    requested_query: str = "",
) -> bool:
    """Exclude non-SDXL / LLM / incompatible runtime families unless explicitly requested."""
    req_hay = f"{requested_base} {requested_query}".lower()
    base_raw = str(card_data.get("base_model") or "")
    hay = f"{repo_id} {pipeline_tag} {base_raw} {' '.join(tags)}".lower()

    for tok in EXCLUDED_FAMILY_TOKENS:
        if tok in hay:
            # Allow if the user explicitly searched for this family or picked it in Base filter
            clean_tok = tok.rstrip("-")
            if clean_tok and clean_tok in req_hay:
                continue
            # Special case: "flux" allowed when base filter is "Flux.1 D"
            if clean_tok == "flux" and "flux" in req_hay:
                continue
            return True
    return False


def filter_downloadable_weights(
    filenames: list[str],
    category: str,
) -> list[str]:
    """Return usable weight file paths from a repo's file list.

    - Requires .safetensors (or .pth/.pt for upscalers & embeddings).
    - Excludes .ckpt/.pickle/.onnx/.gguf/etc.
    - Excludes sharded-only diffusers subfolders unless a root single-file exists
      (with exception for standalone VAE root diffusion_pytorch_model.safetensors).
    """
    allow_pth = category in ("upscalers", "embeddings")
    allowed_exts = {".safetensors", ".pth", ".pt"} if allow_pth else {".safetensors"}

    candidates: list[str] = []
    for f in filenames:
        low = f.lower()
        ext = Path(low).suffix
        if ext in EXCLUDED_WEIGHT_EXTS or ext not in allowed_exts:
            continue
        if SHARD_RE.search(low):
            continue
        candidates.append(f)

    if not candidates:
        return []

    root_files = [f for f in candidates if "/" not in f]
    # Standalone VAE: root diffusion_pytorch_model.safetensors is valid!
    if root_files:
        # Exclude nested diffusers component files when root single-file(s) exist
        non_diffusers = [
            f for f in candidates
            if not any(f.lower().startswith(sub) for sub in DIFFUSERS_SUBFOLDERS)
        ]
        return non_diffusers or root_files

    # No root files: check if all files are inside diffusers component subfolders
    non_diffusers = [
        f for f in candidates
        if not any(f.lower().startswith(sub) for sub in DIFFUSERS_SUBFOLDERS)
    ]
    if non_diffusers:
        return non_diffusers

    # All files are inside diffusers subfolders (e.g. unet/, text_encoder/, vae/) -> exclude
    return []


def score_weight_file(path: str, category: str, repo_id: str = "") -> tuple[int, int, str]:
    """Lower sort key = better recommended file."""
    low = path.lower()
    name = Path(low).name
    is_root = 0 if "/" not in path else 1
    score = 0

    if category == "vae":
        if "fp16-fix" in name or "fp16_fix" in name:
            score -= 40
        if "vae" in name:
            score -= 20
        if "fp32" in name:
            score -= 10
        if name == "diffusion_pytorch_model.safetensors":
            score -= 5
    elif category == "upscalers":
        if low.endswith(".safetensors"):
            score -= 20
        elif low.endswith(".pth"):
            score -= 15
        repo_stem = repo_id.split("/")[-1].lower() if "/" in repo_id else repo_id.lower()
        if repo_stem and repo_stem in name:
            score -= 25
    elif category == "loras":
        if "lora" in name:
            score -= 15
        if "fp16" in name or "bf16" in name:
            score -= 5
    else:
        # Checkpoints / general
        if "fp16" in name or "bf16" in name:
            score -= 20
        if "pruned" in name or "emaonly" in name:
            score -= 15
        if "inpaint" in name or "refiner" in name or "controlnet" in name:
            score += 30
        if name == "diffusion_pytorch_model.safetensors":
            score += 20

    # Slight preference for .safetensors over .pth/.pt
    if low.endswith(".safetensors"):
        score -= 5

    return (is_root, score, low)


def detect_preview_url(
    repo_id: str,
    siblings: list[str],
    card_data: dict[str, Any],
    revision: str = "main",
) -> str:
    """Zero-extra-request preview image detection from siblings[] or cardData.widget[]."""
    image_files: list[tuple[int, str]] = []
    for f in siblings:
        low = f.lower()
        if Path(low).suffix not in IMAGE_EXTS:
            continue
        if any(bad in low for bad in ("logo", "icon", "badge", "favicon", "avatar")):
            continue
        prio = 50
        if any(k in low for k in ("sample", "preview", "example", "banner", "grid", "cover", "thumb")):
            prio -= 30
        if any(low.startswith(p) for p in ("images/", "samples/", "examples/", "assets/", "previews/")):
            prio -= 15
        if "/" not in low:
            prio -= 5
        image_files.append((prio, f))

    if image_files:
        image_files.sort(key=lambda x: (x[0], x[1].lower()))
        return _hf_resolve_url(repo_id, image_files[0][1], revision=revision)

    # Fallback: cardData.widget[].output.url
    widgets = card_data.get("widget")
    if isinstance(widgets, list):
        for w in widgets:
            if not isinstance(w, dict):
                continue
            out = w.get("output")
            if isinstance(out, dict):
                u = str(out.get("url") or "").strip()
                if not u:
                    continue
                if u.startswith("https://"):
                    return u
                if not u.startswith("http://"):
                    return _hf_resolve_url(repo_id, u, revision=revision)

    return ""


def extract_readme_preview_url(readme_text: str, repo_id: str, revision: str = "main") -> str:
    """Extract first non-badge image URL from a README.md."""
    if not readme_text:
        return ""
    # Match Markdown ![alt](url) and HTML <img ... src="url">
    candidates: list[str] = []
    for m in re.finditer(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", readme_text):
        candidates.append(m.group(1).strip())
    for m in re.finditer(r'<img[^>]+src=["\']([^"\']+)["\']', readme_text, re.IGNORECASE):
        candidates.append(m.group(1).strip())

    for raw in candidates:
        low = raw.lower()
        if any(b in low for b in BADGE_HOST_FRAGMENTS):
            continue
        if any(b in low for b in ("logo", "icon", "badge", "favicon")):
            continue
        if raw.startswith("https://"):
            return raw
        if raw.startswith("http://"):
            continue
        clean = raw.lstrip("./")
        if Path(clean.lower()).suffix in IMAGE_EXTS:
            return _hf_resolve_url(repo_id, clean, revision=revision)
    return ""


def extract_trigger_words(card_data: dict[str, Any]) -> list[str]:
    """Extract trigger/instance words from HF cardData when available."""
    words: list[str] = []
    for key in ("instance_prompt", "trigger_words", "activation_text", "trained_words"):
        val = card_data.get(key)
        if isinstance(val, str) and val.strip():
            words.append(val.strip())
        elif isinstance(val, list):
            for item in val:
                s = str(item or "").strip()
                if s:
                    words.append(s)
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for w in words:
        if w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return out[:12]


def clean_tags(tags: list[str], limit: int = 3) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for t in tags:
        s = str(t or "").strip()
        low = s.lower()
        if not s or low in NOISY_EXACT_TAGS or low.startswith(NOISY_TAG_PREFIXES):
            continue
        if len(s) > 28:
            continue
        if low not in seen:
            seen.add(low)
            out.append(s)
            if len(out) >= limit:
                break
    return out


class HuggingFaceBrowser:
    """Thin client for Hugging Face Hub search and model inspection."""

    def __init__(
        self,
        http_client_factory: Optional[Callable[[], httpx.Client]] = None,
    ) -> None:
        self._http_client_factory = http_client_factory

    def _make_client(self, timeout: float = 15.0) -> httpx.Client:
        if self._http_client_factory is not None:
            return self._http_client_factory()
        return httpx.Client(timeout=timeout, follow_redirects=False)

    def _build_headers(self) -> dict[str, str]:
        headers = {"User-Agent": USER_AGENT}
        token = session_secrets.get_hf_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _base_search_keyword(self, base: str) -> str:
        b = (base or "").strip().lower()
        if "pony" in b:
            return "pony"
        if "illustrious" in b:
            return "illustrious"
        if "1.5" in b or "sd15" in b:
            return "sd15"
        if "flux" in b:
            return "flux"
        if "sdxl" in b:
            return "sdxl"
        return ""

    def _build_search_params(
        self,
        *,
        query: str,
        model_type: str,
        base: str,
        sort: str,
        fetch_limit: int,
        cursor: Optional[str],
    ) -> list[tuple[str, str]]:
        q = (query or "").strip()
        mtype = (model_type or "").strip()
        base_kw = self._base_search_keyword(base)
        sort_val = sort if sort in VALID_SORTS else "downloads"

        params: list[tuple[str, str]] = [
            ("sort", sort_val),
            ("direction", "-1"),
            ("limit", str(fetch_limit)),
        ]
        if cursor:
            params.append(("cursor", cursor))

        for field in EXPAND_FIELDS:
            params.append(("expand[]", field))

        mlow = mtype.lower()
        if mlow == "checkpoint":
            params.append(("pipeline_tag", "text-to-image"))
            search_str = q or base_kw or "sdxl"
            if base_kw and base_kw not in search_str.lower():
                search_str = f"{search_str} {base_kw}"
            params.append(("search", search_str))
        elif mlow == "lora":
            params.append(("pipeline_tag", "text-to-image"))
            params.append(("filter", "lora"))
            search_str = q or base_kw or "sdxl"
            if base_kw and base_kw not in search_str.lower():
                search_str = f"{search_str} {base_kw}"
            params.append(("search", search_str))
        elif mlow == "vae":
            if q:
                search_str = q if "vae" in q.lower() else f"{q} sdxl vae"
            elif base_kw == "sd15":
                search_str = "sd15 vae"
            elif base_kw == "flux":
                search_str = "flux vae"
            else:
                search_str = "sdxl vae"
            params.append(("search", search_str))
        elif mlow == "upscaler":
            if q:
                params.append(("search", q))
            else:
                params.append(("filter", "super-resolution"))
        elif mlow in ("embedding", "embedding (ti)", "textualinversion"):
            params.append(("filter", "textual-inversion"))
            if q:
                params.append(("search", q))
            elif base_kw:
                params.append(("search", base_kw))
        elif mlow in ("text encoder", "text_encoder"):
            search_str = q or "clip_l"
            params.append(("search", search_str))
        else:
            # All Types
            params.append(("pipeline_tag", "text-to-image"))
            search_str = q or base_kw or "sdxl"
            if base_kw and base_kw not in search_str.lower():
                search_str = f"{search_str} {base_kw}"
            params.append(("search", search_str))

        return params

    def _normalize_search_item(
        self,
        raw: dict[str, Any],
        *,
        hint_type: str = "",
        requested_base: str = "",
        requested_query: str = "",
        apply_filters: bool = True,
    ) -> Optional[dict[str, Any]]:
        repo_id = str(raw.get("id") or raw.get("modelId") or "").strip()
        if not repo_id:
            return None

        tags = [str(t) for t in (raw.get("tags") or []) if t]
        pipeline_tag = str(raw.get("pipeline_tag") or "")
        card_data = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
        siblings_raw = raw.get("siblings") or []
        sibling_names = [
            str(s.get("rfilename") or "")
            for s in siblings_raw
            if isinstance(s, dict) and s.get("rfilename")
        ]

        if apply_filters and _is_excluded_family(
            repo_id,
            tags,
            pipeline_tag,
            card_data,
            requested_base=requested_base,
            requested_query=requested_query,
        ):
            return None

        category = infer_category(repo_id, tags, sibling_names, pipeline_tag=pipeline_tag, hint_type=hint_type)
        weights = filter_downloadable_weights(sibling_names, category)
        if apply_filters and not weights:
            return None

        weights.sort(key=lambda p: score_weight_file(p, category, repo_id))
        best_file = weights[0] if weights else ""

        author = str(raw.get("author") or (repo_id.split("/")[0] if "/" in repo_id else "Unknown"))
        title = repo_id.split("/", 1)[1] if "/" in repo_id else repo_id
        gated = bool(raw.get("gated"))
        base_badge = infer_base_badge(repo_id, tags, card_data, category, sibling_names)
        preview_url = detect_preview_url(repo_id, sibling_names, card_data)

        return {
            "repo_id": repo_id,
            "title": title,
            "author": author,
            "downloads": int(raw.get("downloads") or 0),
            "likes": int(raw.get("likes") or 0),
            "gated": gated,
            "type": category_to_type_label(category),
            "inferred_category": category,
            "base_model": base_badge,
            "preview_url": preview_url,
            "best_file": best_file,
            "file_count": len(weights),
            "tags": clean_tags(tags, limit=3),
            "last_modified": str(raw.get("lastModified") or ""),
            "hf_url": f"{HF_WEB_BASE}/{repo_id}",
        }

    def search_models(
        self,
        *,
        query: str = "",
        model_type: str = "",
        base: str = "",
        sort: str = "downloads",
        limit: int = 20,
        cursor: Optional[str] = None,
    ) -> dict[str, Any]:
        # Direct repo_id or HF URL lookup
        direct_repo = parse_hf_lookup(query)
        if direct_repo and not cursor:
            detail = self.get_model_detail(direct_repo)
            summary_item = {
                "repo_id": detail["repo_id"],
                "title": detail["title"],
                "author": detail["author"],
                "downloads": detail["downloads"],
                "likes": detail["likes"],
                "gated": detail["gated"],
                "type": detail["type"],
                "inferred_category": detail["inferred_category"],
                "base_model": detail["base_model"],
                "preview_url": detail["preview_url"],
                "best_file": detail["best_file"],
                "file_count": len(detail["files"]),
                "tags": detail["tags"],
                "last_modified": detail["last_modified"],
                "hf_url": detail["hf_url"],
            }
            return {
                "items": [summary_item],
                "lookup_match": True,
                "repo_id": direct_repo,
                "detail": detail,
                "next_cursor": None,
                "token_configured": session_secrets.has_hf_token(),
            }

        page_size = max(1, min(int(limit or 20), 40))
        fetch_limit = 40
        params = self._build_search_params(
            query=query,
            model_type=model_type,
            base=base,
            sort=sort,
            fetch_limit=fetch_limit,
            cursor=cursor,
        )

        try:
            with self._make_client(timeout=15.0) as client:
                resp = client.get(f"{HF_API_BASE}/models", params=params, headers=self._build_headers())
        except httpx.HTTPError as exc:
            raise HuggingFaceApiError(f"Could not reach Hugging Face Hub: {exc}", status_code=502) from exc

        if resp.status_code >= 400:
            detail_msg = f"Hugging Face API returned HTTP {resp.status_code}."
            if resp.status_code in (401, 403):
                detail_msg = "Hugging Face rejected the request (check your HF token or switch to Public Mode)."
            elif resp.status_code == 429:
                detail_msg = "Hugging Face rate-limited this request. Wait a moment or add an HF token."
            raise HuggingFaceApiError(detail_msg, status_code=resp.status_code)

        try:
            raw_list = resp.json()
        except Exception as exc:
            raise HuggingFaceApiError("Invalid JSON response from Hugging Face Hub.", status_code=502) from exc

        if not isinstance(raw_list, list):
            raw_list = []

        items: list[dict[str, Any]] = []
        for entry in raw_list:
            if not isinstance(entry, dict):
                continue
            norm = self._normalize_search_item(
                entry,
                hint_type=model_type,
                requested_base=base,
                requested_query=query,
                apply_filters=True,
            )
            if norm is not None:
                items.append(norm)
                if len(items) >= page_size:
                    break

        next_cursor = _extract_next_cursor(resp.headers.get("link")) if raw_list else None
        return {
            "items": items,
            "lookup_match": False,
            "next_cursor": next_cursor,
            "token_configured": session_secrets.has_hf_token(),
        }

    def get_model_detail(self, repo_id: str, revision: str = "main") -> dict[str, Any]:
        clean_repo = (repo_id or "").strip().strip("/")
        if not REPO_ID_RE.match(clean_repo):
            raise HuggingFaceApiError(f"Invalid Hugging Face repository ID: {repo_id!r}", status_code=400)
        rev = (revision or "main").strip() or "main"
        if ".." in rev or "/" in rev:
            raise HuggingFaceApiError(f"Invalid revision: {revision!r}", status_code=400)

        headers = self._build_headers()
        try:
            with self._make_client(timeout=15.0) as client:
                meta_resp = client.get(f"{HF_API_BASE}/models/{clean_repo}", headers=headers)
                if meta_resp.status_code == 404:
                    raise HuggingFaceApiError(f"Hugging Face model '{clean_repo}' not found.", status_code=404)
                if meta_resp.status_code in (401, 403):
                    raise HuggingFaceApiError(
                        f"Access to '{clean_repo}' requires a Hugging Face token (private or gated repo).",
                        status_code=meta_resp.status_code,
                    )
                if meta_resp.status_code >= 400:
                    raise HuggingFaceApiError(
                        f"Hugging Face API returned HTTP {meta_resp.status_code} for '{clean_repo}'.",
                        status_code=meta_resp.status_code,
                    )
                meta = meta_resp.json()

                # Fetch tree for exact file sizes (lfs.size / size)
                tree_entries: list[dict[str, Any]] = []
                tree_resp = client.get(
                    f"{HF_API_BASE}/models/{clean_repo}/tree/{quote(rev, safe='')}",
                    params={"recursive": "true"},
                    headers=headers,
                )
                if tree_resp.status_code == 200:
                    parsed_tree = tree_resp.json()
                    if isinstance(parsed_tree, list):
                        tree_entries = [e for e in parsed_tree if isinstance(e, dict) and e.get("type") == "file"]

                tags = [str(t) for t in (meta.get("tags") or []) if t]
                pipeline_tag = str(meta.get("pipeline_tag") or "")
                card_data = meta.get("cardData") if isinstance(meta.get("cardData"), dict) else {}
                siblings_names = [
                    str(s.get("rfilename") or "")
                    for s in (meta.get("siblings") or [])
                    if isinstance(s, dict) and s.get("rfilename")
                ]

                size_map: dict[str, int] = {}
                tree_paths: list[str] = []
                for entry in tree_entries:
                    p = str(entry.get("path") or "")
                    if not p:
                        continue
                    tree_paths.append(p)
                    lfs = entry.get("lfs")
                    if isinstance(lfs, dict) and lfs.get("size"):
                        size_map[p] = int(lfs["size"])
                    else:
                        size_map[p] = int(entry.get("size") or 0)

                all_paths = tree_paths or siblings_names
                category = infer_category(clean_repo, tags, all_paths, pipeline_tag=pipeline_tag)
                weight_paths = filter_downloadable_weights(all_paths, category)
                # If filtered empty on an explicit detail view, fall back to any .safetensors/.pth/.pt
                if not weight_paths:
                    weight_paths = [
                        p for p in all_paths
                        if Path(p.lower()).suffix in {".safetensors", ".pth", ".pt"}
                    ]
                weight_paths.sort(key=lambda p: score_weight_file(p, category, clean_repo))

                files: list[dict[str, Any]] = []
                for idx, p in enumerate(weight_paths):
                    files.append(
                        {
                            "path": p,
                            "filename": Path(p).name,
                            "size_bytes": int(size_map.get(p, 0)),
                            "recommended": idx == 0,
                            "download_url": _hf_resolve_url(clean_repo, p, revision=rev),
                        }
                    )

                preview_url = detect_preview_url(clean_repo, all_paths, card_data, revision=rev)
                if not preview_url and not bool(meta.get("gated")):
                    # Optional README first non-badge image fallback (bounded, short timeout)
                    try:
                        rm_resp = client.get(
                            f"{HF_WEB_BASE}/{clean_repo}/raw/{quote(rev, safe='')}/README.md",
                            headers=headers,
                            timeout=4.0,
                        )
                        if rm_resp.status_code == 200:
                            preview_url = extract_readme_preview_url(rm_resp.text[:65536], clean_repo, revision=rev)
                    except Exception:
                        pass
        except HuggingFaceApiError:
            raise
        except httpx.HTTPError as exc:
            raise HuggingFaceApiError(f"Could not reach Hugging Face Hub: {exc}", status_code=502) from exc

        author = str(meta.get("author") or clean_repo.split("/")[0])
        title = clean_repo.split("/", 1)[1]
        gated = bool(meta.get("gated"))
        revisions = ["main"] if rev == "main" else ["main", rev]

        return {
            "repo_id": clean_repo,
            "title": title,
            "author": author,
            "downloads": int(meta.get("downloads") or 0),
            "likes": int(meta.get("likes") or 0),
            "gated": gated,
            "token_configured": session_secrets.has_hf_token(),
            "type": category_to_type_label(category),
            "inferred_category": category,
            "base_model": infer_base_badge(clean_repo, tags, card_data, category, all_paths),
            "preview_url": preview_url,
            "best_file": files[0]["path"] if files else "",
            "files": files,
            "revisions": revisions,
            "revision": rev,
            "trigger_words": extract_trigger_words(card_data),
            "tags": clean_tags(tags, limit=6),
            "last_modified": str(meta.get("lastModified") or ""),
            "hf_url": f"{HF_WEB_BASE}/{clean_repo}",
        }


hf_browser = HuggingFaceBrowser()
