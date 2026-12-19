"""Structured parsing / serialization of Kohya per-epoch sample prompt lines.

Kohya's library/sampling.py line_to_prompt_dict splits each line on " --" and
reads the flags --n (negative prompt), --w, --h, --s (steps), --l (CFG
scale), --d (seed), plus a few extras (--ss, --g ...). Plinth's Step 4 UI shows
each line as a structured card; these helpers convert between the two representations
without losing information, and the browser uses a matching JavaScript implementation in
app/static/app.js.
"""

from __future__ import annotations

import re
from typing import Any, Optional

DEFAULT_NEGATIVE_PROMPT = "cartoon, anime, 3d render, plastic skin, blurry, deformed, bad anatomy, watermark"

_KNOWN = {
    "w": ("width", r"(\d+)"),
    "h": ("height", r"(\d+)"),
    "d": ("seed", r"(\d+)"),
    "s": ("steps", r"(\d+)"),
    "l": ("cfg", r"([\d\.]+)"),
}


def _empty_entry() -> dict[str, Any]:
    return {
        "prompt": "",
        "negative_prompt": "",
        "width": None,
        "height": None,
        "steps": None,
        "cfg": None,
        "seed": None,
        "extra_flags": [],
    }


def parse_sample_prompt_line(line: str) -> dict[str, Any]:
    """Parse one Kohya sample prompt line into a structured dict (mirrors Kohya's own split)."""
    entry = _empty_entry()
    parts = (line or "").strip().split(" --")
    entry["prompt"] = parts[0].strip()
    for parg in parts[1:]:
        matched = False
        for flag, (key, pattern) in _KNOWN.items():
            m = re.match(flag + r" " + pattern, parg, re.IGNORECASE)
            if m:
                raw = m.group(1)
                try:
                    entry[key] = float(raw) if key == "cfg" else int(raw)
                    if key == "steps":
                        entry[key] = max(0, min(1000, entry[key]))
                except ValueError:
                    entry["extra_flags"].append("--" + parg.rstrip())
                matched = True
                break
        if matched:
            continue
        m = re.match(r"n (.+)", parg, re.IGNORECASE)
        if m:
            entry["negative_prompt"] = m.group(1).strip()
            continue
        if parg.strip():
            entry["extra_flags"].append("--" + parg.rstrip())
    return entry


def parse_sample_prompts(lines: list[str]) -> list[dict[str, Any]]:
    return [parse_sample_prompt_line(l) for l in lines if (l or "").strip() and not l.lstrip().startswith("#")]


def _fmt_num(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _clean_text(text: Optional[str]) -> str:
    # Each prompt must stay on one line; Kohya turns a literal backslash-n into a line break.
    return re.sub(r"\s*\r?\n\s*", " ", (text or "")).strip()


def serialize_sample_prompt(entry: dict[str, Any]) -> str:
    """Serialize a structured dict back into one Kohya sample prompt line."""
    prompt = _clean_text(entry.get("prompt"))
    if not prompt:
        return ""
    out = prompt
    neg = _clean_text(entry.get("negative_prompt"))
    if neg:
        out += " --n " + neg
    for key, flag in (("width", "w"), ("height", "h"), ("steps", "s"), ("cfg", "l"), ("seed", "d")):
        value = entry.get(key)
        if value is None or value == "":
            continue
        out += f" --{flag} {_fmt_num(value)}"
    for extra in entry.get("extra_flags") or []:
        extra = str(extra).strip()
        if extra:
            out += " " + (extra if extra.startswith("--") else "--" + extra)
    return out


def serialize_sample_prompts(entries: list[dict[str, Any]]) -> list[str]:
    return [s for s in (serialize_sample_prompt(e) for e in entries) if s]
