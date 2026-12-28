"""Non-destructive pooled-only live preference steering for SDXL/Pony generation.

Shared between the web API (readiness status) and native_worker.py (generation-time nudge).
Zero FastAPI dependencies; works with either torch tensors or plain float lists for fast unit testing.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence

STEERING_VERSION = "v1"
DEFAULT_STEERING_STRENGTH = 0.06
MAX_STEERING_STRENGTH = 0.12
MIN_UP_FOR_STEERING = 5
MIN_DOWN_FOR_STEERING = 5
MIN_DISTINCT_PROMPTS_FOR_STEERING = 3
MIN_DIRECTION_NORM = 0.02
RAMP_LOW_COUNT = 5
RAMP_HIGH_COUNT = 15
STEERING_STEP_WINDOW_RATIO = 0.68  # Apply steering on first ~65-70% of base steps only

_LORA_TAG_RE = re.compile(r"<lora:[^>]+>", re.IGNORECASE)
_PONY_SCORE_TOKEN_RE = re.compile(
    r"(?:^|[,\s])(?:score_\d(?:_up)?|source_(?:pony|anime|furry|cartoon)|rating_(?:safe|questionable|explicit|sensitive))(?=$|[,\s])",
    re.IGNORECASE,
)


def strip_lora_tags(prompt: str) -> str:
    """Remove all <lora:...> tags from a prompt string and tidy commas/whitespace."""
    text = _LORA_TAG_RE.sub("", str(prompt or ""))
    parts = [p.strip() for p in text.split(",") if p.strip()]
    return ", ".join(parts)


def strip_prompt_boilerplate(prompt: str) -> str:
    """Strip <lora:...> tags and Pony score/source/rating boilerplate for semantic hashing/encoding."""
    text = _LORA_TAG_RE.sub("", str(prompt or ""))
    prev = None
    while prev != text:
        prev = text
        text = _PONY_SCORE_TOKEN_RE.sub(" ", text)
    parts = [re.sub(r"\s+", " ", p).strip() for p in text.split(",")]
    cleaned = ", ".join(p for p in parts if p)
    return cleaned


def normalize_prompt_for_hash(prompt: str) -> str:
    """Canonical lowercase prompt string with <lora:...> and Pony score boilerplate stripped."""
    cleaned = strip_prompt_boilerplate(prompt)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def compute_prompt_hash(prompt: str) -> str:
    """Return sha256 hex digest of normalized prompt (with <lora:...> and Pony boilerplate stripped)."""
    norm = normalize_prompt_for_hash(prompt)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def infer_model_family(
    checkpoint: str = "",
    prompt: str = "",
    *,
    path: Optional[Any] = None,
    manual_override: Optional[str] = None,
) -> str:
    """Infer checkpoint model family ('sdxl', 'pony', 'illustrious', ...) via unified detector.

    Prompt text is intentionally ignored so prompt keywords can never override checkpoint family.
    """
    _ = prompt
    from app.services.safetensors_io import detect_model_family

    det = detect_model_family(
        path=path,
        filename=str(checkpoint or ""),
        manual_override=manual_override,
    )
    return str(det.get("family") or "sdxl")


def _normalize_ckpt_name(name: str) -> str:
    s = str(name or "").strip().replace("\\", "/")
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    return s.lower()


def _lora_name_set(loras: Any) -> set[str]:
    out: set[str] = set()
    if not loras:
        return out
    for item in loras:
        if isinstance(item, dict):
            n = str(item.get("name") or item.get("filename") or "").strip().lower()
        else:
            n = str(item or "").strip().lower()
        if n:
            if "/" in n:
                n = n.rsplit("/", 1)[-1]
            if n.endswith(".safetensors"):
                n = n[: -len(".safetensors")]
            out.add(n)
    return out


def _recency_weight(timestamp_iso: str, now_ts: Optional[float] = None, half_life_days: float = 45.0) -> float:
    """Mild recency decay in [0.55, 1.0] so newer taste gently outweighs very old ratings."""
    if not timestamp_iso:
        return 0.85
    try:
        dt = datetime.fromisoformat(str(timestamp_iso).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ref = now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp()
        age_days = max(0.0, (ref - dt.timestamp()) / 86400.0)
        decay = 0.5 ** (age_days / max(1.0, half_life_days))
        return 0.55 + 0.45 * decay
    except Exception:
        return 0.85


def filter_and_weight_ratings(
    ratings: Sequence[dict[str, Any]],
    *,
    model_family: str,
    active_checkpoint: str = "",
    active_loras: Optional[Sequence[Any]] = None,
    now_ts: Optional[float] = None,
) -> tuple[list[tuple[dict[str, Any], float]], dict[str, Any]]:
    """Hard-partition by model_family and compute hierarchical weights with mild recency decay.

    Weights:
      - matching checkpoint + overlapping LoRAs (when active_loras non-empty): 1.5
      - matching checkpoint: 1.0
      - other checkpoints in same model_family: 0.35, dropping to 0.0 once active checkpoint
        itself has >= 5 up AND >= 5 down.
    """
    raw_fam = (model_family or "").strip().lower()
    if raw_fam in ("", "auto", "automatic"):
        target_family = infer_model_family(active_checkpoint) if active_checkpoint else "sdxl"
    else:
        target_family = raw_fam
    active_ckpt_norm = _normalize_ckpt_name(active_checkpoint)
    active_lora_set = _lora_name_set(active_loras)

    family_records: list[dict[str, Any]] = []
    for r in ratings:
        verdict = str(r.get("verdict") or "").strip().lower()
        if verdict not in ("up", "down"):
            continue
        rec_family = str(r.get("model_family") or "").strip().lower()
        if not rec_family:
            params = r.get("params") or {}
            rec_family = infer_model_family(params.get("checkpoint", ""), params.get("prompt", ""))
        if rec_family != target_family:
            continue
        family_records.append(r)

    ckpt_up = 0
    ckpt_down = 0
    if active_ckpt_norm:
        for r in family_records:
            rec_ckpt = _normalize_ckpt_name((r.get("params") or {}).get("checkpoint", ""))
            if rec_ckpt == active_ckpt_norm:
                if r.get("verdict") == "up":
                    ckpt_up += 1
                else:
                    ckpt_down += 1
    drop_cross_ckpt = bool(active_ckpt_norm and ckpt_up >= MIN_UP_FOR_STEERING and ckpt_down >= MIN_DOWN_FOR_STEERING)

    weighted: list[tuple[dict[str, Any], float]] = []
    for r in family_records:
        params = r.get("params") or {}
        rec_ckpt = _normalize_ckpt_name(params.get("checkpoint", ""))
        rec_loras = _lora_name_set(params.get("loras"))
        if active_ckpt_norm and rec_ckpt == active_ckpt_norm:
            if active_lora_set and rec_loras and (active_lora_set & rec_loras):
                base_w = 1.5
            else:
                base_w = 1.0
        elif not active_ckpt_norm:
            base_w = 1.0
        else:
            base_w = 0.0 if drop_cross_ckpt else 0.35

        if base_w <= 0.0:
            continue
        w = base_w * _recency_weight(str(r.get("timestamp") or ""), now_ts=now_ts)
        weighted.append((r, w))

    scope = "checkpoint" if drop_cross_ckpt else f"family:{target_family}"
    meta = {
        "model_family": target_family,
        "scope": scope,
        "ckpt_up": ckpt_up,
        "ckpt_down": ckpt_down,
        "drop_cross_ckpt": drop_cross_ckpt,
    }
    return weighted, meta


def compute_effective_alpha(
    requested_strength: float,
    up_count: int,
    down_count: int,
) -> float:
    """Compute cold-start ramped steering alpha, hard-capped at MAX_STEERING_STRENGTH (0.12).

    Linearly ramps from 0.5x at 5+5 ratings to 1.0x at 15+15 ratings.
    """
    clamped = max(0.0, min(MAX_STEERING_STRENGTH, float(requested_strength)))
    min_side = min(int(up_count), int(down_count))
    if min_side < MIN_UP_FOR_STEERING:
        return 0.0
    if min_side >= RAMP_HIGH_COUNT:
        ramp = 1.0
    else:
        span = max(1, RAMP_HIGH_COUNT - RAMP_LOW_COUNT)
        ramp = 0.5 + 0.5 * ((min_side - RAMP_LOW_COUNT) / float(span))
    return clamped * ramp


def evaluate_steering_readiness(
    ratings: Sequence[dict[str, Any]],
    *,
    model_family: str = "",
    active_checkpoint: str = "",
    active_loras: Optional[Sequence[Any]] = None,
) -> dict[str, Any]:
    """Evaluate whether live steering has enough ratings to activate."""
    raw_fam = (model_family or "").strip().lower()
    resolved_fam = (
        (infer_model_family(active_checkpoint) if active_checkpoint else "")
        if raw_fam in ("", "auto", "automatic")
        else raw_fam
    )
    if resolved_fam:
        weighted, scope_meta = filter_and_weight_ratings(
            ratings,
            model_family=resolved_fam,
            active_checkpoint=active_checkpoint,
            active_loras=active_loras,
        )
        recs = [r for r, _ in weighted]
    else:
        recs = [r for r in ratings if str(r.get("verdict") or "") in ("up", "down")]
        scope_meta = {"model_family": "all", "scope": "all"}

    up = sum(1 for r in recs if r.get("verdict") == "up")
    down = sum(1 for r in recs if r.get("verdict") == "down")
    distinct_hashes = {
        str(r.get("prompt_hash") or compute_prompt_hash((r.get("params") or {}).get("prompt", "")))
        for r in recs
    }
    distinct_hashes.discard("")
    n_distinct = len(distinct_hashes)

    ready = (
        up >= MIN_UP_FOR_STEERING
        and down >= MIN_DOWN_FOR_STEERING
        and n_distinct >= MIN_DISTINCT_PROMPTS_FOR_STEERING
    )
    if ready:
        status_text = f"Ready ({up} liked · {down} skipped across {n_distinct} prompts)"
    else:
        need_parts: list[str] = []
        if up < MIN_UP_FOR_STEERING:
            need_parts.append(f"{MIN_UP_FOR_STEERING - up} more 👍")
        if down < MIN_DOWN_FOR_STEERING:
            need_parts.append(f"{MIN_DOWN_FOR_STEERING - down} more 👎")
        if n_distinct < MIN_DISTINCT_PROMPTS_FOR_STEERING:
            need_parts.append(f"{MIN_DISTINCT_PROMPTS_FOR_STEERING - n_distinct} more distinct prompts")
        status_text = f"Needs {', '.join(need_parts)} to activate live steering"

    return {
        "ready": ready,
        "up": up,
        "down": down,
        "distinct_prompts": n_distinct,
        "status_text": status_text,
        **scope_meta,
    }


def _vec_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in v))


def compute_steering_direction(
    ratings: Sequence[dict[str, Any]],
    encode_pooled_fn: Callable[[str], Sequence[float]],
    *,
    model_family: str,
    active_checkpoint: str = "",
    active_loras: Optional[Sequence[Any]] = None,
    requested_strength: float = DEFAULT_STEERING_STRENGTH,
    pooled_cache: Optional[dict[str, list[float]]] = None,
    now_ts: Optional[float] = None,
) -> dict[str, Any]:
    """Compute unit steering direction d = normalize(mu_up - mu_down) and effective alpha.

    Groups by prompt_hash and caches encoded pooled vectors in pooled_cache (keyed by prompt_hash)
    so repeated ratings on the same prompt do not re-run CLIP-G.
    """
    weighted, scope_meta = filter_and_weight_ratings(
        ratings,
        model_family=model_family,
        active_checkpoint=active_checkpoint,
        active_loras=active_loras,
        now_ts=now_ts,
    )
    up_items = [(r, w) for r, w in weighted if r.get("verdict") == "up"]
    down_items = [(r, w) for r, w in weighted if r.get("verdict") == "down"]
    up_count = len(up_items)
    down_count = len(down_items)

    prompt_text_by_hash: dict[str, str] = {}
    for r, _ in weighted:
        raw_p = str((r.get("params") or {}).get("prompt") or "")
        ph = str(r.get("prompt_hash") or "") or compute_prompt_hash(raw_p)
        if ph not in prompt_text_by_hash:
            prompt_text_by_hash[ph] = strip_prompt_boilerplate(raw_p)

    n_distinct = len(prompt_text_by_hash)
    if (
        up_count < MIN_UP_FOR_STEERING
        or down_count < MIN_DOWN_FOR_STEERING
        or n_distinct < MIN_DISTINCT_PROMPTS_FOR_STEERING
    ):
        return {
            "active": False,
            "reason": "below_threshold",
            "status_text": (
                f"Live steering inactive: need >= {MIN_UP_FOR_STEERING} up, >= {MIN_DOWN_FOR_STEERING} down, "
                f">= {MIN_DISTINCT_PROMPTS_FOR_STEERING} distinct prompts "
                f"(have {up_count} up, {down_count} down, {n_distinct} prompts in {model_family})."
            ),
            "direction": None,
            "alpha": 0.0,
            "direction_norm": 0.0,
            "up_count": up_count,
            "down_count": down_count,
            "distinct_prompts": n_distinct,
            "scope": scope_meta["scope"],
            "steering_hash": "",
        }

    cache = pooled_cache if pooled_cache is not None else {}

    def _get_vec(ph: str) -> list[float]:
        if ph not in cache:
            raw_vec = encode_pooled_fn(prompt_text_by_hash[ph])
            if hasattr(raw_vec, "detach"):
                raw_vec = raw_vec.detach().float().cpu().flatten().tolist()
            cache[ph] = [float(x) for x in raw_vec]
        return cache[ph]

    dim: Optional[int] = None
    sum_up: list[float] = []
    w_up_total = 0.0
    for r, w in up_items:
        raw_p = str((r.get("params") or {}).get("prompt") or "")
        ph = str(r.get("prompt_hash") or "") or compute_prompt_hash(raw_p)
        vec = _get_vec(ph)
        if dim is None:
            dim = len(vec)
            sum_up = [0.0] * dim
        for i in range(dim):
            sum_up[i] += w * vec[i]
        w_up_total += w

    sum_down: list[float] = [0.0] * (dim or 0)
    w_down_total = 0.0
    for r, w in down_items:
        raw_p = str((r.get("params") or {}).get("prompt") or "")
        ph = str(r.get("prompt_hash") or "") or compute_prompt_hash(raw_p)
        vec = _get_vec(ph)
        if dim is None:
            dim = len(vec)
            sum_down = [0.0] * dim
        for i in range(dim):
            sum_down[i] += w * vec[i]
        w_down_total += w

    if not dim or w_up_total <= 0.0 or w_down_total <= 0.0:
        return {
            "active": False,
            "reason": "empty_vectors",
            "status_text": "Live steering inactive: could not compute pooled embeddings.",
            "direction": None,
            "alpha": 0.0,
            "direction_norm": 0.0,
            "up_count": up_count,
            "down_count": down_count,
            "distinct_prompts": n_distinct,
            "scope": scope_meta["scope"],
            "steering_hash": "",
        }

    mu_up = [x / w_up_total for x in sum_up]
    mu_down = [x / w_down_total for x in sum_down]
    diff = [mu_up[i] - mu_down[i] for i in range(dim)]
    diff_norm = _vec_norm(diff)

    if diff_norm < MIN_DIRECTION_NORM:
        return {
            "active": False,
            "reason": "low_norm",
            "status_text": (
                f"Live steering inactive: taste signal too weak (||mu_up - mu_down||={diff_norm:.4f} < {MIN_DIRECTION_NORM})."
            ),
            "direction": None,
            "alpha": 0.0,
            "direction_norm": diff_norm,
            "up_count": up_count,
            "down_count": down_count,
            "distinct_prompts": n_distinct,
            "scope": scope_meta["scope"],
            "steering_hash": "",
        }

    direction = [x / diff_norm for x in diff]
    alpha = compute_effective_alpha(requested_strength, up_count, down_count)
    h_src = f"{STEERING_VERSION}|{scope_meta['scope']}|{up_count}|{down_count}|{alpha:.4f}|" + ",".join(
        f"{x:.4f}" for x in direction[:16]
    )
    steering_hash = hashlib.sha256(h_src.encode("utf-8")).hexdigest()[:10]

    return {
        "active": alpha > 0.0,
        "reason": "active" if alpha > 0.0 else "zero_strength",
        "status_text": f"Live steering active ({up_count} up / {down_count} down, alpha={alpha:.3f}, {scope_meta['scope']})",
        "direction": direction,
        "alpha": alpha,
        "direction_norm": diff_norm,
        "up_count": up_count,
        "down_count": down_count,
        "distinct_prompts": n_distinct,
        "scope": scope_meta["scope"],
        "steering_hash": steering_hash,
    }


def apply_pooled_steering_vec(
    p: Sequence[float],
    n: Optional[Sequence[float]],
    direction: Sequence[float],
    alpha: float,
) -> tuple[list[float], Optional[list[float]]]:
    """Pure-Python norm-preserving directional nudge on pooled positive & negative vectors.

    p_out = normalize(p + alpha * ||p|| * d) * ||p||
    n_out = normalize(n - 0.5 * alpha * ||n|| * d) * ||n||
    """
    a = max(0.0, min(MAX_STEERING_STRENGTH, float(alpha)))
    d_norm = _vec_norm(direction)
    if a <= 0.0 or d_norm <= 1e-12:
        return [float(x) for x in p], ([float(x) for x in n] if n is not None else None)
    d = [float(x) / d_norm for x in direction]

    def _nudge(vec: Sequence[float], coeff: float) -> list[float]:
        v = [float(x) for x in vec]
        v_norm = _vec_norm(v)
        if v_norm <= 1e-12:
            return v
        shifted = [v[i] + coeff * v_norm * d[i] for i in range(len(v))]
        s_norm = _vec_norm(shifted)
        if s_norm <= 1e-12:
            return v
        scale = v_norm / s_norm
        return [x * scale for x in shifted]

    p_out = _nudge(p, a)
    n_out = _nudge(n, -0.5 * a) if n is not None else None
    return p_out, n_out


def apply_pooled_steering_tensor(
    pooled_pos: Any,
    pooled_neg: Any,
    direction: Sequence[float],
    alpha: float,
) -> tuple[Any, Any]:
    """Torch-tensor norm-preserving directional nudge on SDXL pooled embeddings."""
    import torch

    a = max(0.0, min(MAX_STEERING_STRENGTH, float(alpha)))
    if a <= 0.0 or pooled_pos is None:
        return pooled_pos, pooled_neg

    d = torch.tensor(list(direction), dtype=torch.float32, device=pooled_pos.device)
    d_norm = torch.linalg.vector_norm(d)
    if float(d_norm.item()) <= 1e-12:
        return pooled_pos, pooled_neg
    d = d / d_norm
    while d.ndim < pooled_pos.ndim:
        d = d.unsqueeze(0)

    def _nudge(t: Any, coeff: float) -> Any:
        if t is None:
            return None
        orig_dtype = t.dtype
        tf = t.float()
        norms = torch.linalg.vector_norm(tf, dim=-1, keepdim=True)
        shifted = tf + coeff * norms * d
        s_norms = torch.linalg.vector_norm(shifted, dim=-1, keepdim=True).clamp(min=1e-12)
        out = shifted * (norms / s_norms)
        return out.to(dtype=orig_dtype)

    return _nudge(pooled_pos, a), _nudge(pooled_neg, -0.5 * a)


def compute_steering_cutoff_step(total_steps: int, window_ratio: float = STEERING_STEP_WINDOW_RATIO) -> int:
    """Return the 0-based step index after which pooled steering switches back to unsteered embeds."""
    n = max(1, int(total_steps))
    if n <= 2:
        return 0
    steered_steps = max(1, min(n - 1, int(round(n * float(window_ratio)))))
    return steered_steps - 1
