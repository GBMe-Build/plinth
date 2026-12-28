"""A1111 / Forge Neo PNG Info metadata extraction and parameter parsing."""

from __future__ import annotations

import io
import re
from typing import Any, Optional

from PIL import Image

LORA_TAG_RE = re.compile(r"<lora:([^:>]+):([+-]?\d*(?:\.\d+)?)(?::[^>]*)?>", re.IGNORECASE)
# Key-value parser for the A1111/Forge settings line, respecting quoted values
SETTINGS_KV_RE = re.compile(r'([A-Za-z0-9 _\-/]+?):\s*("(?:\\.|[^"\\])*"|[^,]+)(?:,\s*|$)')


def extract_png_parameters(image_bytes: bytes) -> str:
    """Extract A1111/Forge generation parameters string from PNG/WebP/JPEG bytes."""
    if not image_bytes:
        return ""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            info = img.info or {}
            params = info.get("parameters")
            if isinstance(params, bytes):
                params = params.decode("utf-8", errors="replace")
            if isinstance(params, str) and params.strip():
                return params.strip()

            # Fallback: check PIL PNG text chunks directly if present
            text_chunks = getattr(img, "text", None)
            if isinstance(text_chunks, dict):
                t_params = text_chunks.get("parameters")
                if isinstance(t_params, str) and t_params.strip():
                    return t_params.strip()

            # Fallback: EXIF UserComment (tag 37510 / 0x9286) for JPEG/WebP exports
            exif = img.getexif()
            if exif:
                user_comment = exif.get(37510)
                if isinstance(user_comment, bytes):
                    if user_comment.startswith(b"UNICODE\x00"):
                        decoded = user_comment[8:].decode("utf-16-be", errors="ignore")
                    elif user_comment.startswith(b"ASCII\x00\x00\x00"):
                        decoded = user_comment[8:].decode("utf-8", errors="ignore")
                    else:
                        decoded = user_comment.decode("utf-8", errors="ignore")
                    if "Steps:" in decoded:
                        return decoded.strip()
                elif isinstance(user_comment, str) and "Steps:" in user_comment:
                    return user_comment.strip()
    except Exception:
        return ""
    return ""


def _parse_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val.strip().strip('"'))
    except (ValueError, TypeError):
        return None


def _parse_int(val: Optional[str]) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(float(val.strip().strip('"')))
    except (ValueError, TypeError):
        return None


def extract_loras_from_prompt(prompt: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract <lora:name:weight> tags from prompt and return (cleaned_prompt, loras)."""
    loras: list[dict[str, Any]] = []
    seen: dict[str, int] = {}

    for match in LORA_TAG_RE.finditer(prompt or ""):
        name = match.group(1).strip()
        weight = _parse_float(match.group(2))
        if weight is None:
            weight = 1.0
        if name in seen:
            loras[seen[name]]["weight"] = weight
        else:
            seen[name] = len(loras)
            loras.append({"name": name, "weight": round(weight, 3)})

    cleaned = LORA_TAG_RE.sub("", prompt or "")
    # Clean up stray commas/spaces left after stripping LoRA tags
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"^[\s,]+|[\s,]+$", "", cleaned)
    cleaned = re.sub(r"  +", " ", cleaned)
    return cleaned, loras


def parse_a1111_parameters(raw_text: str) -> dict[str, Any]:
    """Parse an A1111 / Forge Neo generation parameters block into structured fields."""
    text = (raw_text or "").replace("\r\n", "\n").strip()
    result: dict[str, Any] = {
        "prompt": "",
        "full_prompt": "",
        "negative_prompt": "",
        "loras": [],
        "steps": None,
        "sampler": None,
        "scheduler": None,
        "cfg_scale": None,
        "seed": None,
        "width": None,
        "height": None,
        "model": None,
        "model_hash": None,
        "enable_hr": False,
        "hr_upscaler": None,
        "hr_scale": None,
        "hr_second_pass_steps": None,
        "denoising_strength": None,
        "hr_cfg": None,
        "enable_face_detailer": False,
        "face_denoise": None,
        "face_steps": None,
        "face_padding": None,
        "face_max_faces": None,
        "clip_skip": None,
        "vae": None,
        "vae_hash": None,
        "lora_hashes": {},
        "extra": {},
        "raw_parameters": text,
    }
    if not text:
        return result

    lines = text.split("\n")
    settings_line_idx: Optional[int] = None
    for idx in range(len(lines) - 1, -1, -1):
        if re.match(r"^Steps:\s*\d+", lines[idx].strip()):
            settings_line_idx = idx
            break

    if settings_line_idx is not None:
        settings_line = lines[settings_line_idx].strip()
        prompt_block = "\n".join(lines[:settings_line_idx]).strip()
    else:
        settings_line = ""
        prompt_block = text

    # Split prompt_block into positive and negative prompt
    neg_match = re.search(r"(?:^|\n)Negative prompt:\s*", prompt_block)
    if neg_match:
        full_prompt = prompt_block[: neg_match.start()].strip()
        negative_prompt = prompt_block[neg_match.end() :].strip()
    else:
        full_prompt = prompt_block.strip()
        negative_prompt = ""

    cleaned_prompt, loras = extract_loras_from_prompt(full_prompt)
    result["full_prompt"] = full_prompt
    result["prompt"] = cleaned_prompt
    result["negative_prompt"] = negative_prompt
    result["loras"] = loras

    # Parse key-value pairs from the settings line
    kv: dict[str, str] = {}
    if settings_line:
        for m in SETTINGS_KV_RE.finditer(settings_line):
            key = m.group(1).strip()
            val = m.group(2).strip()
            if len(val) >= 2 and val.startswith('"') and val.endswith('"'):
                val = val[1:-1]
            kv[key] = val

    result["steps"] = _parse_int(kv.get("Steps"))
    result["sampler"] = kv.get("Sampler") or None
    result["scheduler"] = kv.get("Schedule type") or kv.get("Scheduler") or None
    result["cfg_scale"] = _parse_float(kv.get("CFG scale"))
    result["seed"] = _parse_int(kv.get("Seed"))
    result["model"] = kv.get("Model") or None
    result["model_hash"] = kv.get("Model hash") or None
    result["clip_skip"] = _parse_int(kv.get("Clip skip"))
    result["vae"] = kv.get("VAE") or None
    result["vae_hash"] = kv.get("VAE hash") or None

    size_str = kv.get("Size", "")
    size_m = re.match(r"^(\d+)\s*[xX×]\s*(\d+)$", size_str.strip())
    if size_m:
        result["width"] = int(size_m.group(1))
        result["height"] = int(size_m.group(2))

    # LoRAs recorded only in "Lora hashes: name: hash, name2: hash" (no <lora:> tags in prompt)
    lora_hashes: dict[str, str] = {}
    raw_hashes = kv.get("Lora hashes") or ""
    if raw_hashes:
        for part in raw_hashes.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                lname, lhash = part.rsplit(":", 1)
                lora_hashes[lname.strip()] = lhash.strip()
            else:
                lora_hashes[part] = ""
    result["lora_hashes"] = lora_hashes
    if not loras and lora_hashes:
        result["loras"] = [{"name": n, "weight": 1.0} for n in lora_hashes]

    # Hires Fix parameters
    hr_upscaler = kv.get("Hires upscaler") or None
    hr_scale = _parse_float(kv.get("Hires upscale"))
    hr_steps = _parse_int(kv.get("Hires steps"))
    denoising = _parse_float(kv.get("Denoising strength"))

    has_hr = any(
        k in kv
        for k in ("Hires upscale", "Hires upscaler", "Hires steps", "Hires resize")
    )
    result["enable_hr"] = has_hr
    result["hr_upscaler"] = hr_upscaler
    result["hr_scale"] = hr_scale
    result["hr_second_pass_steps"] = hr_steps
    result["denoising_strength"] = denoising
    result["hr_cfg"] = _parse_float(kv.get("Hires CFG Scale") or kv.get("Hires CFG"))

    # Face Detailer (Plinth): "Face detailer: denoise=0.4/steps=16/padding=48/max_faces=3"
    fd_raw = kv.get("Face detailer") or kv.get("Face Detailer")
    if fd_raw is not None and str(fd_raw).strip().lower() not in ("", "off", "false", "none", "0"):
        result["enable_face_detailer"] = True
        fd_text = str(fd_raw)
        for fd_key, out_key, conv in (
            ("denoise", "face_denoise", _parse_float),
            ("steps", "face_steps", _parse_int),
            ("padding", "face_padding", _parse_int),
            ("max_faces", "face_max_faces", _parse_int),
        ):
            m = re.search(rf"(?:^|[/,;\s]){fd_key}\s*=\s*([-+]?\d*\.?\d+)", fd_text, re.IGNORECASE)
            if m:
                result[out_key] = conv(m.group(1))

    # Live preference steering (Plinth)
    steering_raw = kv.get("Steering")
    if steering_raw is not None and str(steering_raw).strip().lower() in ("on", "true", "1", "yes"):
        st_strength = _parse_float(kv.get("Steering strength"))
        result["improve_while_generating"] = True
        if st_strength is not None:
            result["steering_strength"] = max(0.0, min(0.12, st_strength))
        result["steering_info"] = {
            "active": True,
            "version": kv.get("Steering version") or "v1",
            "strength": result.get("steering_strength"),
            "scope": kv.get("Steering scope") or "",
            "counts": kv.get("Steering counts") or "",
            "hash": kv.get("Steering hash") or "",
        }

    known_keys = {
        "Steps",
        "Sampler",
        "Schedule type",
        "Scheduler",
        "CFG scale",
        "Seed",
        "Size",
        "Model",
        "Model hash",
        "Clip skip",
        "VAE",
        "VAE hash",
        "Lora hashes",
        "Hires upscaler",
        "Hires upscale",
        "Hires steps",
        "Hires resize",
        "Denoising strength",
        "Hires CFG Scale",
        "Hires CFG",
        "Face detailer",
        "Face Detailer",
        "Steering",
        "Steering version",
        "Steering strength",
        "Steering scope",
        "Steering counts",
        "Steering hash",
    }
    result["extra"] = {k: v for k, v in kv.items() if k not in known_keys}

    return result
