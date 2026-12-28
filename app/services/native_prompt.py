"""Prompt weighting, <lora:> extraction, A1111 PNG Info serialization, and Face Detailer mask blending.

Pure Python + Pillow (zero torch dependency) so both the Plinth FastAPI server and
the Kohya-venv native_worker subprocess can import and share identical logic.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFilter
from PIL.PngImagePlugin import PngInfo

_LORA_TAG_RE = re.compile(
    r"<lora:([^:>]+):([-+]?\d*\.?\d+)(?::([-+]?\d*\.?\d+))?>",
    re.IGNORECASE,
)


def extract_loras_and_clean_prompt(
    prompt: str,
    extra_loras: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract <lora:name:weight> tags from prompt and merge with explicit LoRA chips without duplicates.

    Returns (cleaned_prompt, merged_loras) where each item in merged_loras has:
      {"name": str, "weight": float, "te_weight": float | None}
    """
    text = str(prompt or "")
    merged: list[dict[str, Any]] = []
    seen: dict[str, int] = {}

    def _add(
        name: str,
        weight: float,
        te_weight: Optional[float] = None,
        path: Optional[str] = None,
    ) -> None:
        clean_name = str(name or "").strip()
        if not clean_name:
            return
        key = clean_name.lower()
        clean_path = str(path or "").strip()
        if key in seen:
            # A prompt <lora:...> tag has no path; keep the exact file path from the LoRA chip if present.
            existing = merged[seen[key]]
            if clean_path and not existing.get("path"):
                existing["path"] = clean_path
            return
        seen[key] = len(merged)
        item: dict[str, Any] = {"name": clean_name, "weight": float(weight)}
        if te_weight is not None:
            item["te_weight"] = float(te_weight)
        if clean_path:
            item["path"] = clean_path
        merged.append(item)

    for m in _LORA_TAG_RE.finditer(text):
        lname = m.group(1).strip()
        try:
            w = float(m.group(2))
        except ValueError:
            w = 1.0
        te_w: Optional[float] = None
        if m.group(3) is not None:
            try:
                te_w = float(m.group(3))
            except ValueError:
                te_w = None
        _add(lname, w, te_w)

    for item in extra_loras or []:
        if not isinstance(item, dict):
            continue
        lname = str(item.get("name") or "").strip()
        try:
            w = float(item.get("weight", 1.0))
        except (TypeError, ValueError):
            w = 1.0
        te_raw = item.get("te_weight")
        te_w = float(te_raw) if te_raw is not None else None
        _add(lname, w, te_w, path=item.get("path"))

    cleaned = _LORA_TAG_RE.sub(" ", text)
    # Clean stray whitespace and orphan commas caused by tag removal
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"^\s*,\s*", "", cleaned)
    cleaned = re.sub(r"\s*,\s*$", "", cleaned)
    cleaned = cleaned.strip()
    return cleaned, merged


def _parse_weighted_chunk(chunk: str) -> list[tuple[str, float]]:
    r"""Parse A1111 prompt weighting syntax into [(text, weight), ...].

    Supports:
      (word:1.25) -> weight 1.25
      ((word))    -> weight 1.1^2 = 1.21
      [word]      -> weight 1/1.1 ≈ 0.9091
      escaped \( \) \[ \]
    """
    res: list[tuple[str, float]] = []
    round_brackets: list[int] = []
    square_brackets: list[int] = []
    round_mult = 1.1
    square_mult = 1.0 / 1.1

    def _multiply_range(start_idx: int, mult: float) -> None:
        for i in range(start_idx, len(res)):
            t, w = res[i]
            res[i] = (t, round(w * mult, 6))

    token_re = re.compile(
        r"\\\(|\\\)|\\\[|\\\]|\\\\|\(|\[|:\s*([-+]?\d*\.?\d+)\s*\)|\)|\]|[^\\()\[\]:]+|:"
    )

    for m in token_re.finditer(chunk):
        tok = m.group(0)
        weight_grp = m.group(1)
        if tok.startswith("\\") and len(tok) == 2:
            res.append((tok[1], 1.0))
        elif tok == "(":
            round_brackets.append(len(res))
        elif tok == "[":
            square_brackets.append(len(res))
        elif weight_grp is not None and round_brackets:
            try:
                mult = float(weight_grp)
            except ValueError:
                mult = round_mult
            _multiply_range(round_brackets.pop(), mult)
        elif tok == ")" and round_brackets:
            _multiply_range(round_brackets.pop(), round_mult)
        elif tok == "]" and square_brackets:
            _multiply_range(square_brackets.pop(), square_mult)
        else:
            res.append((tok, 1.0))

    for pos in round_brackets:
        _multiply_range(pos, round_mult)
    for pos in square_brackets:
        _multiply_range(pos, square_mult)

    # Merge adjacent spans with equal weight
    merged: list[tuple[str, float]] = []
    for txt, w in res:
        if not txt:
            continue
        if merged and abs(merged[-1][1] - w) < 1e-6:
            merged[-1] = (merged[-1][0] + txt, w)
        else:
            merged.append((txt, w))
    return merged


def parse_weighted_prompt(prompt: str) -> list[list[tuple[str, float]]]:
    """Split prompt on standalone BREAK keywords and parse A1111 weighting in each chunk."""
    text = str(prompt or "").strip()
    if not text:
        return [[("", 1.0)]]
    chunks = [c.strip() for c in re.split(r"\bBREAK\b", text) if c.strip()]
    if not chunks:
        return [[("", 1.0)]]
    return [_parse_weighted_chunk(c) for c in chunks]

def build_token_chunks(
    prompt: str,
    tokenize_fn: Any,
    *,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    max_length: int = 77,
) -> list[tuple[list[int], list[float], bool]]:
    """Convert an A1111/Forge weighted prompt into 77-token (ids, weights, has_content) chunks.

    - Each standalone BREAK starts a fresh 75-token content chunk (never flattened to ", ").
    - Per-token weights preserve (word:1.3), ((word)), [word], and escaped literal parens.
    - BOS, EOS, and padding tokens receive weight 1.0.
    """
    content_cap = max(1, int(max_length) - 2)
    break_segments = parse_weighted_prompt(prompt)
    chunks: list[tuple[list[int], list[float], bool]] = []

    def _finalize_chunk(tok_ids: list[int], tok_weights: list[float]) -> tuple[list[int], list[float], bool]:
        has_content = len(tok_ids) > 0
        pad_count = content_cap - len(tok_ids)
        ids = [int(bos_id)] + tok_ids + [int(eos_id)] + [int(pad_id)] * pad_count
        weights = [1.0] + tok_weights + [1.0] * (1 + pad_count)
        return ids, weights, has_content

    for seg in break_segments:
        seg_ids: list[int] = []
        seg_weights: list[float] = []
        for span_text, w in seg:
            if not span_text:
                continue
            tids = list(tokenize_fn(span_text))
            if not tids:
                continue
            wf = float(w)
            seg_ids.extend(int(t) for t in tids)
            seg_weights.extend([wf] * len(tids))
        if not seg_ids:
            chunks.append(_finalize_chunk([], []))
        else:
            for start in range(0, len(seg_ids), content_cap):
                chunks.append(
                    _finalize_chunk(
                        seg_ids[start : start + content_cap],
                        seg_weights[start : start + content_cap],
                    )
                )

    if not chunks:
        chunks.append(_finalize_chunk([], []))
    return chunks


def to_compel_prompt(prompt: str) -> str:
    """Convert A1111 weighting syntax into Compel syntax cleanly."""
    chunks = parse_weighted_prompt(prompt)
    out_chunks: list[str] = []
    for chunk in chunks:
        parts: list[str] = []
        for txt, w in chunk:
            if abs(w - 1.0) < 1e-4:
                parts.append(txt)
            else:
                safe = txt.replace("(", "\\(").replace(")", "\\)")
                parts.append(f"({safe}){w:.3f}".rstrip("0").rstrip("."))
        out_chunks.append("".join(parts).strip())
    return ", ".join(c for c in out_chunks if c)


def format_prompt_with_loras(clean_prompt: str, loras: list[dict[str, Any]]) -> str:
    """Re-append <lora:name:weight> tags to clean_prompt for A1111 PNG Info metadata."""
    out = (clean_prompt or "").strip()
    for l in loras or []:
        name = str(l.get("name") or "").strip()
        if not name:
            continue
        w = float(l.get("weight", 1.0))
        w_str = f"{w:.3f}".rstrip("0").rstrip(".") or "0"
        te_raw = l.get("te_weight")
        if te_raw is not None and abs(float(te_raw) - w) > 1e-4:
            te_str = f"{float(te_raw):.3f}".rstrip("0").rstrip(".") or "0"
            tag = f"<lora:{name}:{w_str}:{te_str}>"
        else:
            tag = f"<lora:{name}:{w_str}>"
        if f"<lora:{name.lower()}:" not in out.lower():
            out = f"{out} {tag}".strip() if out else tag
    return out


def build_a1111_parameters(
    *,
    prompt: str,
    negative_prompt: str = "",
    steps: int = 28,
    sampler: str = "Euler a",
    scheduler: str = "Karras",
    cfg_scale: float = 6.5,
    seed: int = 0,
    width: int = 832,
    height: int = 1152,
    model: str = "",
    clip_skip: int = 2,
    vae: str = "",
    text_encoders: Optional[list[str]] = None,
    enable_hr: bool = False,
    hr_scale: float = 1.5,
    hr_steps: int = 0,
    hr_upscaler: str = "Latent",
    hr_cfg: Optional[float] = None,
    denoising_strength: float = 0.35,
    enable_face_detailer: bool = False,
    face_denoise: float = 0.4,
    face_steps: int = 16,
    face_padding: Optional[int] = None,
    face_max_faces: Optional[int] = None,
    model_hash: str = "",
    loras: Optional[list[dict[str, Any]]] = None,
    engine: str = "Plinth Native",
    steering_info: Optional[dict[str, Any]] = None,
) -> str:
    """Build an A1111-compatible PNG Info parameters string that round-trips through parse_a1111_parameters()."""
    full_prompt = format_prompt_with_loras(prompt, loras or [])
    kv_parts: list[str] = [
        f"Steps: {int(steps)}",
        f"Sampler: {sampler}",
        f"Schedule type: {scheduler}",
        f"CFG scale: {cfg_scale:g}",
        f"Seed: {int(seed)}",
        f"Size: {int(width)}x{int(height)}",
    ]
    if model:
        kv_parts.append(f"Model: {model}")
    if model_hash:
        kv_parts.append(f"Model hash: {model_hash}")
    if clip_skip and int(clip_skip) > 0:
        kv_parts.append(f"Clip skip: {int(clip_skip)}")
    if vae:
        kv_parts.append(f"VAE: {vae}")
    if text_encoders:
        kv_parts.append(f"Text encoders: {' | '.join(text_encoders)}")
    if enable_hr:
        kv_parts.append(f"Hires upscale: {hr_scale:g}")
        kv_parts.append(f"Hires steps: {int(hr_steps)}")
        kv_parts.append(f"Hires upscaler: {hr_upscaler}")
        if hr_cfg is not None and float(hr_cfg) > 0:
            kv_parts.append(f"Hires CFG Scale: {float(hr_cfg):g}")
        kv_parts.append(f"Denoising strength: {denoising_strength:g}")
    if enable_face_detailer:
        fd_value = f"denoise={face_denoise:g}/steps={int(face_steps)}"
        if face_padding is not None:
            fd_value += f"/padding={int(face_padding)}"
        if face_max_faces is not None:
            fd_value += f"/max_faces={int(face_max_faces)}"
        kv_parts.append(f"Face detailer: {fd_value}")
    if steering_info and steering_info.get("active"):
        kv_parts.append("Steering: on")
        kv_parts.append(f"Steering version: {steering_info.get('version') or 'v1'}")
        kv_parts.append(f"Steering strength: {float(steering_info.get('alpha', 0.0)):.3f}")
        if steering_info.get("scope"):
            kv_parts.append(f"Steering scope: {steering_info['scope']}")
        kv_parts.append(
            f"Steering counts: {int(steering_info.get('up_count', 0))}up/{int(steering_info.get('down_count', 0))}down"
        )
        if steering_info.get("steering_hash"):
            kv_parts.append(f"Steering hash: {steering_info['steering_hash']}")
    if engine:
        kv_parts.append(f"Engine: {engine}")

    lines: list[str] = [full_prompt]
    if negative_prompt:
        lines.append(f"Negative prompt: {negative_prompt}")
    lines.append(", ".join(kv_parts))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Checkpoint AutoV2 short hash (first 10 hex chars of the file SHA256, A1111-compatible)
# ---------------------------------------------------------------------------

_AUTOV2_MEM: dict[tuple[str, int, int], str] = {}
_AUTOV2_PENDING: set[tuple[str, int, int]] = set()
_AUTOV2_LOCK = threading.Lock()
# Files at or below this size are hashed inline (fast); larger checkpoints are hashed in a
# background thread so generation never stalls on multi-GB disk reads.
AUTOV2_INLINE_MAX_BYTES = 64 * 1024 * 1024


def _autov2_cache_path(path: Path) -> Path:
    return Path(f"{path}.plinth-autov2.json")


def _autov2_key(path: Path) -> Optional[tuple[str, int, int]]:
    try:
        st = path.stat()
    except OSError:
        return None
    return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))


def _valid_sha256(value: Any) -> str:
    s = str(value or "").strip().lower()
    return s if re.fullmatch(r"[0-9a-f]{64}", s) else ""


def _autov2_from_disk(path: Path, key: tuple[str, int, int]) -> str:
    # 1) Our own cache file, keyed by (mtime, size).
    try:
        data = json.loads(_autov2_cache_path(path).read_text(encoding="utf-8"))
        if (
            isinstance(data, dict)
            and int(data.get("mtime_ns", -1)) == key[1]
            and int(data.get("size", -1)) == key[2]
        ):
            sha = _valid_sha256(data.get("sha256"))
            if sha:
                return sha
    except Exception:
        pass
    # 2) Plinth model sidecar written by the Models page (download / CivitAI hash lookup).
    try:
        sidecar = Path(f"{path}.plinth.json")
        if sidecar.exists() and sidecar.stat().st_mtime_ns >= key[1]:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                sha = _valid_sha256(data.get("sha256"))
                if sha:
                    return sha
    except Exception:
        pass
    return ""


def _autov2_compute_and_store(path: Path, key: tuple[str, int, int]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    sha = h.hexdigest()
    # Only persist if the file did not change while hashing.
    if _autov2_key(path) == key:
        with _AUTOV2_LOCK:
            _AUTOV2_MEM[key] = sha
        try:
            cache = _autov2_cache_path(path)
            tmp = cache.with_name(cache.name + f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"mtime_ns": key[1], "size": key[2], "sha256": sha}), encoding="utf-8")
            tmp.replace(cache)
        except Exception:
            pass
    return sha


def _autov2_background(path: Path, key: tuple[str, int, int]) -> None:
    try:
        _autov2_compute_and_store(path, key)
    except Exception:
        pass
    finally:
        with _AUTOV2_LOCK:
            _AUTOV2_PENDING.discard(key)


def checkpoint_autov2(path: Any, *, allow_compute: bool = True) -> str:
    """Return the 10-char AutoV2 hash of a checkpoint without ever blocking on a multi-GB re-hash.

    Order: in-memory cache -> disk cache / Plinth sidecar -> inline SHA256 for small files ->
    background SHA256 for large files (returns "" until ready; later generations include it).
    """
    if not path:
        return ""
    p = Path(str(path))
    key = _autov2_key(p)
    if key is None:
        return ""
    with _AUTOV2_LOCK:
        mem = _AUTOV2_MEM.get(key)
    if mem:
        return mem[:10]
    sha = _autov2_from_disk(p, key)
    if sha:
        with _AUTOV2_LOCK:
            _AUTOV2_MEM[key] = sha
        return sha[:10]
    if not allow_compute:
        return ""
    if key[2] <= AUTOV2_INLINE_MAX_BYTES:
        try:
            return _autov2_compute_and_store(p, key)[:10]
        except Exception:
            return ""
    with _AUTOV2_LOCK:
        if key not in _AUTOV2_PENDING:
            _AUTOV2_PENDING.add(key)
            threading.Thread(
                target=_autov2_background, args=(p, key), name="plinth-autov2", daemon=True
            ).start()
    return ""


def embed_png_parameters(image: Image.Image, parameters_text: str) -> bytes:
    """Encode a PIL image to PNG bytes with an A1111-compatible parameters text chunk."""
    pnginfo = PngInfo()
    if parameters_text:
        pnginfo.add_text("parameters", parameters_text)
    buf = io.BytesIO()
    image.save(buf, format="PNG", pnginfo=pnginfo, compress_level=1)
    return buf.getvalue()


def compute_aspect_preserving_crop_size(
    box_w: int,
    box_h: int,
    *,
    target_long_side: int = 768,
    multiple: int = 8,
    min_side: int = 128,
) -> tuple[int, int]:
    """Return (crop_w, crop_h) preserving the exact aspect ratio of (box_w, box_h) without squashing.

    Scales the longer side to target_long_side and rounds both dimensions to multiples of `multiple`
    (e.g. 8 for SDXL/SD1.5 VAE alignment).
    """
    bw = max(1, int(box_w))
    bh = max(1, int(box_h))
    mult = max(1, int(multiple))
    target = max(mult, int(round(float(target_long_side) / mult)) * mult)
    min_s = max(mult, int(round(float(min_side) / mult)) * mult)

    if bw >= bh:
        out_w = target
        raw_h = target * (bh / float(bw))
        out_h = max(min_s, min(target, int(round(raw_h / mult)) * mult))
    else:
        out_h = target
        raw_w = target * (bw / float(bh))
        out_w = max(min_s, min(target, int(round(raw_w / mult)) * mult))
    return out_w, out_h


def build_face_inpaint_mask(
    crop_w: int,
    crop_h: int,
    *,
    feather_ratio: float = 0.18,
    inner_rect: Optional[tuple[int, int, int, int]] = None,
) -> Image.Image:
    """Build a soft-feathered elliptical face mask whose outer border is strictly 0.

    Eliminates rectangular halo/tone seams while preserving hair, clothing, and background
    outside the face mask bit-for-bit.
    """
    cw = max(1, int(crop_w))
    ch = max(1, int(crop_h))
    fr = max(0.05, min(0.4, float(feather_ratio)))
    margin_x = max(2, int(round(cw * fr))) if cw > 6 else 0
    margin_y = max(2, int(round(ch * fr))) if ch > 6 else 0

    mask = Image.new("L", (cw, ch), 0)
    draw = ImageDraw.Draw(mask)

    if inner_rect is not None:
        rx1, ry1, rx2, ry2 = [int(v) for v in inner_rect]
        # Expand detected face box slightly for natural chin/forehead/cheek blending,
        # while staying strictly inside the feather margin so borders stay 0.
        rw = max(1, rx2 - rx1)
        rh = max(1, ry2 - ry1)
        ex_x = int(round(rw * 0.12))
        ex_y = int(round(rh * 0.14))
        ix1 = max(margin_x, rx1 - ex_x)
        iy1 = max(margin_y, ry1 - ex_y)
        ix2 = min(cw - margin_x, rx2 + ex_x)
        iy2 = min(ch - margin_y, ry2 + ex_y)
        if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
            ix1 = min(margin_x, cw // 2 - 1) if cw > 2 else 0
            iy1 = min(margin_y, ch // 2 - 1) if ch > 2 else 0
            ix2 = max(ix1 + 1, cw - ix1)
            iy2 = max(iy1 + 1, ch - iy1)
    else:
        ix1 = min(margin_x, cw // 2 - 1) if cw > 2 else 0
        iy1 = min(margin_y, ch // 2 - 1) if ch > 2 else 0
        ix2 = max(ix1 + 1, cw - ix1)
        iy2 = max(iy1 + 1, ch - iy1)

    draw.ellipse((ix1, iy1, ix2, iy2), fill=255)
    blur_radius = max(1.0, min(margin_x, margin_y) * 0.55)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # Zero out the 1-2px outer rim explicitly so Gaussian blur tails never leave a rectangular seam
    if cw >= 8 and ch >= 8:
        rim = ImageDraw.Draw(mask)
        rim.rectangle((0, 0, cw - 1, ch - 1), outline=0, width=2)
    return mask


def blend_face_crop_feathered(
    base_img: Image.Image,
    refined_crop: Image.Image,
    box: tuple[int, int, int, int],
    feather_ratio: float = 0.18,
    face_rect: Optional[tuple[int, int, int, int]] = None,
) -> Image.Image:
    """Composite a refined face crop back into base_img using a smooth Gaussian-feathered face mask.

    box is (x1, y1, x2, y2) in base_img pixel coordinates.
    Optional face_rect is (fx1, fy1, fx2, fy2) in base_img coordinates for the actual detected face.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = base_img.size
    x1 = max(0, min(x1, bw - 1))
    y1 = max(0, min(y1, bh - 1))
    x2 = max(x1 + 1, min(x2, bw))
    y2 = max(y1 + 1, min(y2, bh))
    crop_w = x2 - x1
    crop_h = y2 - y1

    resized = refined_crop.convert("RGB").resize((crop_w, crop_h), Image.Resampling.LANCZOS)

    inner_rect: Optional[tuple[int, int, int, int]] = None
    if face_rect is not None:
        fx1, fy1, fx2, fy2 = [int(v) for v in face_rect]
        inner_rect = (fx1 - x1, fy1 - y1, fx2 - x1, fy2 - y1)

    mask = build_face_inpaint_mask(crop_w, crop_h, feather_ratio=feather_ratio, inner_rect=inner_rect)
    out = base_img.convert("RGB").copy()
    out.paste(resized, (x1, y1), mask)
    return out
