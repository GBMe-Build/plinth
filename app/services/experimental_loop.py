"""Experimental Training: limited-data LoRA self-improvement loop.

Reuses Plinth's existing model-family detector (detect_model_family), latent cache
(compute_latent_cache_key), Weight EMA (LoRAWeightEMA), Kohya .safetensors loader,
Diffusion-DPO + SFT + ZeroVramDpoReference + replay helpers, preference ratings
store, and GPU coordinator.

Pure math/decision functions (gates, surprise kNN/band, preference scoring & damping,
prompt axis sampling, deterministic seeds, synthetic cap clamping & loss weights,
probe metrics, rollback & early-stop decisions) are cleanly separated from heavy
model adapters so every rule is unit-testable on CPU with fakes.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageOps

from app.config import ALLOWED_IMAGE_EXTENSIONS, get_paths
from app.services.gpu import detect_gpu
from app.services.gpu_coordinator import GpuBusyError, gpu_coordinator
from app.services.native_engine import find_native_python
from app.services.pod_datasets import list_pod_snapshots
from app.services.preferences import preference_store
from app.services.safetensors_io import detect_model_family
from app.services.train_helpers import (
    SFACE_MODEL_FILENAME,
    YUNET_MODEL_FILENAME,
    compute_latent_cache_key,
    infer_lora_dim_alpha_from_state,
    load_kohya_lora_safetensors,
)
from app.state import project_store, session_secrets

# ---------------------------------------------------------------------------
# Constants & Family Configuration (detect_model_family() driven only)
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

SUPPORTED_EXPERIMENTAL_FAMILIES = frozenset({"sdxl", "pony", "illustrious"})
REQUIRED_GPU_DEPS = ("cv2", "torch", "diffusers", "transformers")

YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
    "face_recognition_sface_2021dec.onnx"
)
CLIP_VISION_MODEL_ID = "openai/clip-vit-large-patch14"

DEFAULT_ROUNDS = 3
MAX_ROUNDS = 5
DEFAULT_ACCEPT_MAX = 12
DEFAULT_SYNTHETIC_CAP_PCT = 35
MIN_SYNTHETIC_CAP_PCT = 25
MAX_SYNTHETIC_CAP_PCT = 40
DEFAULT_RESOLUTION = "832x1152"
DEFAULT_STEPS_PER_ROUND = 150
DEFAULT_EFFECTIVE_BATCH = 2
DEFAULT_UNET_LR = 3e-5
DEFAULT_EMA_DECAY = 0.99
DEFAULT_HUBER_C = 0.1
DEFAULT_MIN_SNR_GAMMA = 5.0
DEFAULT_IP_NOISE_GAMMA = 0.05
DEFAULT_FACE_MASK_WEIGHT = 2.25
DEFAULT_DPO_BETA = 25.0
DEFAULT_SFT_LAMBDA = 0.5
MIN_DPO_RATED_PAIRS = 4
MIN_DATASET_PHOTOS = 10
MAX_DATASET_PHOTOS = 50

FACE_MIN_AREA_RATIO = 0.03
IDENTITY_ABS_THRESHOLD = 0.45
IDENTITY_REL_MARGIN = 0.15
# The relative identity threshold never exceeds this value, so it stays below the
# cosine that real photos of the subject typically reach against their centroid.
IDENTITY_REL_THRESHOLD_CAP = 0.60
# A detected face counts as a separate subject only if its area is at least this
# fraction of the largest face's area; smaller detections are treated as background.
SECONDARY_FACE_MIN_AREA_RATIO = 0.50
# The surprise percentile band is applied only when at least this many candidates reach it.
SURPRISE_BAND_MIN_CANDIDATES = 8
SURPRISE_KNN_K = 8
SURPRISE_PCT_LOW = 35.0
SURPRISE_PCT_HIGH = 90.0
PREF_STRENGTH_WEIGHTS = {"low": 0.1, "medium": 0.2, "high": 0.3}
SPREAD_DAMP_CUTOFF = 0.85

ROLLBACK_IDENTITY_DROP = 0.02
ROLLBACK_SINGLE_PROBE_DROP = 0.08
ROLLBACK_MIN_PASS_RATE = 0.80
ROLLBACK_DIVERSITY_RATIO = 0.90
ROLLBACK_STYLE_DRIFT = 0.15

EARLY_STOP_ID_GAIN = 0.005
EARLY_STOP_DIV_GAIN = 0.02
EARLY_STOP_MIN_PASSED = 4

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
_SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9._-]{1,160}$")

FAMILY_GEN_CONFIG: dict[str, dict[str, Any]] = {
    "sdxl": {
        "style": "natural",
        "prefix": "",
        "cfg": 6.0,
        "steps": 28,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "negative": (
            "blurry, low quality, deformed, bad anatomy, extra limbs, "
            "artifacts, watermark, text, oversaturated"
        ),
    },
    "pony": {
        "style": "tags",
        "prefix": "score_9, score_8_up, score_7_up, ",
        "cfg": 4.5,
        "steps": 24,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "negative": (
            "score_6, score_5, score_4, cartoon, anime, 3d render, "
            "plastic skin, blurry, deformed, bad anatomy, watermark"
        ),
    },
    "illustrious": {
        "style": "booru",
        "prefix": "masterpiece, best quality, newest, ",
        "cfg": 5.5,
        "steps": 24,
        "sampler": "dpmpp_2m",
        "scheduler": "karras",
        "negative": (
            "lowres, bad anatomy, bad hands, worst quality, low quality, "
            "blurry, watermark, signature"
        ),
    },
}

# 6 axes, 12 values each (within 8-12 values per axis)
PROMPT_AXES: dict[str, tuple[str, ...]] = {
    "pose_framing": (
        "head and shoulders portrait",
        "three-quarter view turning slightly",
        "waist-up candid stance",
        "medium full shot standing naturally",
        "relaxed seated three-quarter framing",
        "over-the-shoulder glance",
        "slight side profile",
        "close-up portrait framing",
        "leaning casually against a railing",
        "mid-stride walking shot",
        "arms folded loosely waist-up",
        "looking slightly off-camera medium shot",
    ),
    "lighting": (
        "soft natural window light",
        "warm golden hour sunlight",
        "overcast diffused daylight",
        "gentle studio key light",
        "cool twilight ambient light",
        "dappled afternoon shade",
        "warm indoor tungsten lamp light",
        "subtle rim light from behind",
        "bright airy morning light",
        "moody side lighting",
        "soft neon street glow",
        "crisp open-shade outdoor light",
    ),
    "outfit": (
        "charcoal wool blazer over white tee",
        "cream knit crewneck sweater",
        "light blue oxford button-down shirt",
        "dark denim jacket and plain shirt",
        "olive linen casual shirt",
        "black turtleneck sweater",
        "tailored navy cardigan",
        "heather gray cotton hoodie",
        "beige trench coat over dark top",
        "forest green flannel shirt",
        "crisp white collared shirt",
        "burgundy structured jacket",
    ),
    "setting": (
        "quiet urban cafe interior",
        "sunlit botanical garden path",
        "modern minimalist loft room",
        "brick-walled city sidewalk",
        "wood-paneled library corner",
        "coastal boardwalk at dusk",
        "neutral textured studio backdrop",
        "leafy neighborhood park bench",
        "glass-walled office lobby",
        "rain-damp evening downtown street",
        "cozy living room near bookshelf",
        "stone courtyard with arches",
    ),
    "expression": (
        "warm genuine smile",
        "calm neutral expression",
        "thoughtful relaxed gaze",
        "subtle closed-mouth smile",
        "confident steady look",
        "light candid laugh",
        "curious raised-brow expression",
        "serene peaceful expression",
        "focused attentive look",
        "friendly approachable grin",
        "gentle amused smile",
        "composed poised expression",
    ),
    "camera": (
        "85mm portrait lens shallow depth of field",
        "50mm natural perspective photo",
        "35mm documentary candid photograph",
        "medium format crisp detail",
        "editorial portrait photography",
        "natural film grain 35mm look",
        "sharp eye focus soft bokeh",
        "handheld lifestyle photograph",
        "clean color-graded portrait shot",
        "high-resolution candid still",
        "balanced contrast studio photo",
        "authentic unretouched photograph",
    ),
}

# 12 fixed held-out probe definitions covering all required scenarios
PROBE_TEMPLATES: tuple[dict[str, Any], ...] = (
    {"id": "close_up", "seed": 100001, "desc": "tight close-up portrait, sharp focus on eyes, neutral studio backdrop, natural lighting"},
    {"id": "profile", "seed": 100002, "desc": "clear side profile portrait, soft window light, clean architectural background"},
    {"id": "full_body", "seed": 100003, "desc": "full body standing portrait head to toe, city park walkway, overcast daylight"},
    {"id": "low_light", "seed": 100004, "desc": "waist-up portrait in dim moody low light, warm candlelit cafe interior"},
    {"id": "harsh_sun", "seed": 100005, "desc": "outdoor portrait in bright harsh midday sunlight, crisp shadows, concrete terrace"},
    {"id": "night_neon", "seed": 100006, "desc": "night street portrait with colorful neon signs glowing in background, rain-slick pavement"},
    {"id": "outfit_formal", "seed": 100007, "desc": "medium portrait wearing a tailored dark navy blazer and crisp white shirt, office atrium"},
    {"id": "outfit_casual", "seed": 100008, "desc": "medium portrait wearing a textured oatmeal knit sweater and denim, sunlit porch"},
    {"id": "action_pose", "seed": 100009, "desc": "dynamic mid-stride walking action pose on a city crosswalk, 50mm candid photo"},
    {"id": "seated_pose", "seed": 100010, "desc": "relaxed seated pose in a wooden armchair near a window, soft afternoon light"},
    {"id": "smile", "seed": 100011, "desc": "head and shoulders portrait with a warm genuine smile, bright outdoor open shade"},
    {"id": "older_age", "seed": 100012, "desc": "natural portrait looking slightly older and mature, subtle laugh lines, soft studio light"},
)

REJECT_REASON_LABELS: dict[str, str] = {
    "accepted": "Accepted",
    "no_face": "Rejected · Doesn't look like subject",
    "multiple_faces": "Rejected · Doesn't look like subject",
    "face_too_small": "Rejected · Doesn't look like subject",
    "low_identity": "Rejected · Doesn't look like subject",
    "below_real_p10": "Rejected · Doesn't look like subject",
    "too_similar": "Rejected · Too similar to others",
    "too_different": "Rejected · Too different",
    "below_top_n": "Rejected · Below top cap",
}


class AuxModelUnavailableError(RuntimeError):
    """Raised when required YuNet, SFace, or CLIP vision models are unavailable.

    Never fall back silently to a PIL heuristic for Experimental Training gates.
    """


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_stem(name: str, fallback: str = "experimental_lora") -> str:
    stem = Path(name or fallback).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or fallback
    return stem[:80]


# ---------------------------------------------------------------------------
# Pure Helpers: VRAM tiers, family config, clamps, loss weights, seeds, prompts
# ---------------------------------------------------------------------------


def get_vram_tier_defaults(vram_gb: float) -> dict[str, Any]:
    """Return VRAM-tier defaults for Experimental Training."""
    v = float(vram_gb or 0.0)
    if v >= 20.0:
        candidates = 48
        offload_unet = False
        tier = "high"
    elif v >= 15.0:
        candidates = 32
        offload_unet = True
        tier = "mid"
    else:
        candidates = 24
        offload_unet = True
        tier = "low"
    gb_label = f"{int(round(v))} GB" if v >= 1.0 else "CPU / unknown"
    return {
        "tier": tier,
        "vram_gb": round(v, 1),
        "rounds": DEFAULT_ROUNDS,
        "max_rounds": MAX_ROUNDS,
        "candidates_per_round": candidates,
        "accept_max": DEFAULT_ACCEPT_MAX,
        "resolution": DEFAULT_RESOLUTION,
        "synthetic_cap_pct": DEFAULT_SYNTHETIC_CAP_PCT,
        "offload_unet": offload_unet,
        "vram_note": (
            f"Tuned for your {gb_label} GPU."
            if v >= 1.0
            else "No CUDA GPU detected — defaults tuned for low VRAM."
        ),
    }


def get_family_gen_config(model_family: str) -> dict[str, Any]:
    """Return generation parameters for an SDXL-architecture family."""
    fam = (model_family or "sdxl").strip().lower()
    if fam not in SUPPORTED_EXPERIMENTAL_FAMILIES:
        raise ValueError("This checkpoint isn't supported for training yet.")
    return dict(FAMILY_GEN_CONFIG[fam])


def detect_checkpoint_family(checkpoint_path: Path, explicit_override: str = "") -> str:
    """Detect checkpoint family strictly via detect_model_family()."""
    info = detect_model_family(
        path=checkpoint_path if checkpoint_path.is_file() else None,
        filename=checkpoint_path.name,
        manual_override=explicit_override or None,
    )
    return str(info.get("family") or "sdxl").lower()


def clamp_synthetic_cap(pct: float | int) -> int:
    """Hard-clamp synthetic cap percentage to [25, 40] (real images always >= 60%)."""
    try:
        val = int(round(float(pct)))
    except Exception:
        val = DEFAULT_SYNTHETIC_CAP_PCT
    return max(MIN_SYNTHETIC_CAP_PCT, min(MAX_SYNTHETIC_CAP_PCT, val))


def max_synthetic_count_for_mix(num_real: int, synthetic_cap_pct: int) -> int:
    """Compute maximum synthetic items allowed so real share stays >= (100 - cap)% (>= 60%)."""
    n_real = max(0, int(num_real))
    cap = clamp_synthetic_cap(synthetic_cap_pct) / 100.0
    if n_real == 0 or cap <= 0.0:
        return 0
    return int(math.floor(n_real * cap / (1.0 - cap)))


def compute_synthetic_loss_weight(identity_margin: float) -> float:
    """Loss weight for synthetic images: 0.5 * clip(identity_margin, 0.5, 1.0)."""
    clipped = max(0.5, min(1.0, float(identity_margin)))
    return 0.5 * clipped


def compute_loss_weight_for_item(is_synthetic: bool, identity_margin: float = 1.0) -> float:
    """Real images get weight 1.0; synthetic images get 0.5 * clip(margin, 0.5, 1.0)."""
    if not is_synthetic:
        return 1.0
    return compute_synthetic_loss_weight(identity_margin)


def derive_candidate_seed(run_id: str, round_idx: int, candidate_idx: int) -> int:
    """Deterministic 31-bit positive seed from sha256(run_id, round_idx, candidate_idx)."""
    raw = f"{run_id}|{int(round_idx)}|{int(candidate_idx)}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    seed = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
    return seed if seed > 0 else 1


def derive_candidate_size(
    run_id: str,
    round_idx: int,
    candidate_idx: int,
    base_resolution: str = DEFAULT_RESOLUTION,
) -> tuple[int, int]:
    """75% base resolution (default 832x1152), 25% square (1024x1024) or landscape (1152x832)."""
    try:
        bw_s, bh_s = str(base_resolution or DEFAULT_RESOLUTION).lower().split("x", 1)
        bw, bh = int(bw_s), int(bh_s)
    except Exception:
        bw, bh = 832, 1152
    seed = derive_candidate_seed(run_id, round_idx, candidate_idx)
    bucket = seed % 8
    if bucket == 0:
        return (1024, 1024)
    if bucket == 1:
        return (1152, 832)
    return (bw, bh)


def derive_lora_weight(run_id: str, round_idx: int, candidate_idx: int) -> float:
    """Deterministic LoRA weight in [0.7, 1.0]."""
    raw = f"lora_w|{run_id}|{int(round_idx)}|{int(candidate_idx)}".encode("utf-8")
    u = int.from_bytes(hashlib.sha256(raw).digest()[:4], "big") / float(0xFFFFFFFF)
    return round(0.7 + 0.3 * u, 3)


def format_family_prompt(
    *,
    family: str,
    trigger: str,
    axis_values: dict[str, str],
) -> str:
    """Format a candidate prompt according to the detected model family."""
    cfg = get_family_gen_config(family)
    trig = (trigger or "subject").strip()
    pose = axis_values["pose_framing"]
    expr = axis_values["expression"]
    outfit = axis_values["outfit"]
    setting = axis_values["setting"]
    lighting = axis_values["lighting"]
    camera = axis_values["camera"]
    if cfg["style"] == "natural":
        return (
            f"{trig}, {pose}, {expr}, wearing {outfit}, in a {setting}, "
            f"{lighting}, {camera}"
        )
    return (
        f"{cfg['prefix']}{trig}, {pose}, {expr}, {outfit}, "
        f"{setting}, {lighting}, {camera}"
    )


def sample_round_prompts(
    *,
    run_id: str,
    round_idx: int,
    count: int,
    trigger: str,
    family: str,
    base_resolution: str = DEFAULT_RESOLUTION,
) -> list[dict[str, Any]]:
    """Sample count candidate generation specs for a round.

    Each prompt combines the trigger + 1 value from each of the 6 axes.
    Enforces max 2 uses per axis value per round whenever count <= 2 * len(axis),
    and balanced minimum-cap ceil(count / len(axis)) if count > 2 * len(axis).
    """
    cfg = get_family_gen_config(family)
    n = max(1, int(count))
    rng_seed = derive_candidate_seed(f"axes:{run_id}", round_idx, 0)
    rng = random.Random(rng_seed)

    axis_schedules: dict[str, list[str]] = {}
    for axis_name, values in PROMPT_AXES.items():
        cap = max(2, math.ceil(n / len(values)))
        pool: list[str] = []
        for _ in range(cap):
            chunk = list(values)
            rng.shuffle(chunk)
            pool.extend(chunk)
        axis_schedules[axis_name] = pool[:n]

    specs: list[dict[str, Any]] = []
    for idx in range(n):
        chosen = {axis: axis_schedules[axis][idx] for axis in PROMPT_AXES}
        seed = derive_candidate_seed(run_id, round_idx, idx)
        w, h = derive_candidate_size(run_id, round_idx, idx, base_resolution)
        lora_w = derive_lora_weight(run_id, round_idx, idx)
        prompt = format_family_prompt(family=family, trigger=trigger, axis_values=chosen)
        specs.append(
            {
                "index": idx,
                "seed": seed,
                "width": w,
                "height": h,
                "lora_weight": lora_w,
                "prompt": prompt,
                "negative_prompt": cfg["negative"],
                "cfg": cfg["cfg"],
                "steps": cfg["steps"],
                "sampler": cfg["sampler"],
                "scheduler": cfg["scheduler"],
                "axes": chosen,
            }
        )
    return specs


def build_probe_specs(family: str, trigger: str) -> list[dict[str, Any]]:
    """Build the 12 fixed held-out probe prompts for a given model family."""
    cfg = get_family_gen_config(family)
    trig = (trigger or "subject").strip()
    probes: list[dict[str, Any]] = []
    for tpl in PROBE_TEMPLATES:
        prompt = f"{cfg['prefix']}{trig}, {tpl['desc']}"
        probes.append(
            {
                "id": tpl["id"],
                "seed": int(tpl["seed"]),
                "prompt": prompt,
                "negative_prompt": cfg["negative"],
                "cfg": cfg["cfg"],
                "steps": cfg["steps"],
                "sampler": cfg["sampler"],
                "scheduler": cfg["scheduler"],
                "width": 832,
                "height": 1152,
            }
        )
    return probes


# ---------------------------------------------------------------------------
# Pure Vector / Image Stats / Gate Pipeline / Probe Metrics / Decisions
# ---------------------------------------------------------------------------


def _l2_normalize(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return arr / norm


def cosine_similarity(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    va = _l2_normalize(a)
    vb = _l2_normalize(b)
    if va.size == 0 or vb.size == 0:
        return 0.0
    return float(np.clip(np.dot(va, vb), -1.0, 1.0))


def build_mixed_embedding(
    clip_emb: Sequence[float] | np.ndarray,
    sface_emb: Sequence[float] | np.ndarray,
    latent_16x16: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Mix 0.5*L2(CLIP) + 0.3*L2(SFace) + 0.2*L2(16x16 latent), then L2-normalize."""
    c = 0.5 * _l2_normalize(clip_emb)
    s = 0.3 * _l2_normalize(sface_emb)
    l = 0.2 * _l2_normalize(latent_16x16)
    return _l2_normalize(np.concatenate([c, s, l], axis=0))


def compute_knn_surprise(
    query_emb: np.ndarray,
    buffer_embs: Sequence[np.ndarray],
    k: int = SURPRISE_KNN_K,
) -> float:
    """Mean cosine distance (1 - cos) to the k nearest neighbours in buffer."""
    if not buffer_embs:
        return 1.0
    q = _l2_normalize(query_emb)
    mat = np.stack([_l2_normalize(b) for b in buffer_embs], axis=0)
    sims = np.clip(mat @ q, -1.0, 1.0)
    dists = 1.0 - sims
    k_eff = min(int(k), int(dists.shape[0]))
    nearest = np.partition(dists, k_eff - 1)[:k_eff]
    return float(np.mean(nearest))


def compute_embedding_spread(embeddings: Sequence[np.ndarray]) -> float:
    """Mean pairwise cosine distance across a set of embeddings (diversity / spread)."""
    n = len(embeddings)
    if n < 2:
        return 0.0
    mat = np.stack([_l2_normalize(e) for e in embeddings], axis=0)
    sim_mat = np.clip(mat @ mat.T, -1.0, 1.0)
    iu = np.triu_indices(n, k=1)
    dists = 1.0 - sim_mat[iu]
    return float(np.mean(dists)) if dists.size > 0 else 0.0


def compute_image_sharpness_and_saturation(img: Image.Image) -> tuple[float, float]:
    """Compute mean gradient sharpness and mean HSV saturation for an RGB image."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    if gray.shape[0] >= 3 and gray.shape[1] >= 3:
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        sharpness = float(np.mean(np.abs(lap)))
    else:
        sharpness = 0.0
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
    saturation = float(np.mean(hsv[:, :, 1]))
    return sharpness, saturation


def _zscore(values: Sequence[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return []
    std = float(np.std(arr))
    if std <= 1e-12:
        return [0.0] * int(arr.size)
    mean = float(np.mean(arr))
    return [float((x - mean) / std) for x in arr]


def compute_effective_pref_weight(
    *,
    pref_strength: str,
    uses_auto_proxy: bool,
    spread_now: float,
    spread_round0: float,
) -> float:
    """Compute damped preference weight w.

    - w = 0.1 / 0.2 / 0.3 for low / medium / high (default medium).
    - Auto proxy uses half of w.
    - Damping: w * clip(spread_now / spread_round0, 0, 1); w = 0 when spread_now < 0.85 * spread_round0.
    """
    base_w = PREF_STRENGTH_WEIGHTS.get((pref_strength or "medium").strip().lower(), 0.2)
    if uses_auto_proxy:
        base_w *= 0.5
    if spread_round0 > 1e-12:
        ratio = float(spread_now) / float(spread_round0)
        if ratio < SPREAD_DAMP_CUTOFF:
            return 0.0
        base_w *= max(0.0, min(1.0, ratio))
    return float(base_w)


def significant_face_indices(
    boxes: Sequence[Sequence[float]],
    min_ratio: float = SECONDARY_FACE_MIN_AREA_RATIO,
) -> tuple[int, list[int]]:
    """Return (index of the largest face, indices of faces at least min_ratio of its area).

    Boxes are (x, y, w, h). Smaller detections are treated as background faces.
    """
    if not boxes:
        return -1, []
    areas = [max(0.0, float(b[2])) * max(0.0, float(b[3])) for b in boxes]
    largest = max(range(len(areas)), key=lambda i: areas[i])
    if areas[largest] <= 0.0:
        return largest, [largest]
    keep = [i for i, a in enumerate(areas) if a >= float(min_ratio) * areas[largest] - 1e-9]
    return largest, keep


def format_gate_summary(gate_out: dict[str, Any]) -> str:
    """Plain-English per-reason counts and the relative identity threshold for one round."""
    counts = dict(gate_out.get("reason_counts") or {})
    parts = [
        f"{int(gate_out.get('passed_gates_count') or 0)} passed the gates",
        f"{int(gate_out.get('accepted_count') or 0)} accepted",
    ]
    labels = {
        "no_face": "no face",
        "multiple_faces": "multiple faces",
        "face_too_small": "face too small",
        "low_identity": "low identity",
        "below_real_p10": "below relative identity threshold",
        "too_similar": "too similar",
        "too_different": "too different",
        "below_top_n": "below top cap",
    }
    rejected = [f"{labels.get(k, k)} {int(v)}" for k, v in counts.items() if k != "accepted" and int(v) > 0]
    text = ", ".join(parts)
    if rejected:
        text += "; rejected: " + ", ".join(rejected)
    if gate_out.get("rel_threshold") is not None:
        text += f"; relative identity threshold {float(gate_out['rel_threshold']):.3f}"
    return text


def evaluate_candidates_gates(
    candidates: Sequence[dict[str, Any]],
    *,
    real_centroid: np.ndarray,
    real_cosines: Sequence[float],
    buffer_embeddings: Sequence[np.ndarray],
    pref_strength: str = "medium",
    pref_source: str = "auto",
    spread_now: float = 1.0,
    spread_round0: float = 1.0,
    accept_max: int = DEFAULT_ACCEPT_MAX,
) -> dict[str, Any]:
    """Run all 5 gates in exact order over a round's candidates.

    Returns dict with results, accepted_ids, passed_gates_count, accepted_count,
    rejected_count, reason_counts, rel_threshold, surprise_p35, surprise_p90.
    """
    centroid = _l2_normalize(real_centroid)
    rel_threshold = (
        float(np.percentile(np.asarray(real_cosines, dtype=np.float64), 10)) - IDENTITY_REL_MARGIN
        if real_cosines
        else IDENTITY_ABS_THRESHOLD
    )
    rel_threshold = min(rel_threshold, IDENTITY_REL_THRESHOLD_CAP)

    results: list[dict[str, Any]] = []
    survivors_g3: list[dict[str, Any]] = []

    for cand in candidates:
        rec: dict[str, Any] = {
            "id": cand["id"],
            "accepted": False,
            "reason": "",
            "reason_label": "",
            "identity_cosine": None,
            "face_area_ratio": 0.0,
            "surprise": None,
            "surprise_z": None,
            "pref_raw": None,
            "pref_z": None,
            "pref_weight": 0.0,
            "final_score": None,
            "loss_weight": 0.0,
            "_mixed_emb": None,
            "_cand": cand,
        }
        boxes = list(cand.get("face_boxes") or [])
        img_area = max(1.0, float(cand.get("image_area") or 1.0))

        # Gate 1: exactly 1 significant face covering >= 3% of image area.
        # Faces smaller than SECONDARY_FACE_MIN_AREA_RATIO of the largest face are background.
        if len(boxes) == 0:
            rec["reason"] = "no_face"
            rec["reason_label"] = REJECT_REASON_LABELS["no_face"]
            results.append(rec)
            continue
        largest_idx, significant = significant_face_indices(boxes)
        if len(significant) > 1:
            rec["reason"] = "multiple_faces"
            rec["reason_label"] = REJECT_REASON_LABELS["multiple_faces"]
            results.append(rec)
            continue
        _, _, fw, fh = boxes[largest_idx]
        area_ratio = max(0.0, float(fw) * float(fh)) / img_area
        rec["face_area_ratio"] = round(area_ratio, 4)
        if area_ratio < FACE_MIN_AREA_RATIO:
            rec["reason"] = "face_too_small"
            rec["reason_label"] = REJECT_REASON_LABELS["face_too_small"]
            results.append(rec)
            continue

        # Gate 2: SFace cosine to real centroid >= 0.45
        sface_emb = cand.get("sface_emb")
        cos = cosine_similarity(sface_emb, centroid) if sface_emb is not None else 0.0
        rec["identity_cosine"] = round(cos, 4)
        if cos < IDENTITY_ABS_THRESHOLD:
            rec["reason"] = "low_identity"
            rec["reason_label"] = REJECT_REASON_LABELS["low_identity"]
            results.append(rec)
            continue

        # Gate 3: cosine >= min(10th percentile of real cosines - IDENTITY_REL_MARGIN, cap)
        if cos < rel_threshold:
            rec["reason"] = "below_real_p10"
            rec["reason_label"] = REJECT_REASON_LABELS["below_real_p10"]
            results.append(rec)
            continue

        # Prepare mixed embedding for Gate 4
        mixed = build_mixed_embedding(
            cand["clip_emb"],
            cand["sface_emb"],
            cand["latent_16x16"],
        )
        rec["_mixed_emb"] = mixed
        rec["surprise"] = compute_knn_surprise(mixed, buffer_embeddings, k=SURPRISE_KNN_K)
        results.append(rec)
        survivors_g3.append(rec)

    # Gate 4: Surprise 35th-90th percentile band.
    # Applied only when at least SURPRISE_BAND_MIN_CANDIDATES candidates reach it; with
    # fewer, every candidate is kept and ranked by score in Gate 5. The band never
    # reduces the survivors below min(EARLY_STOP_MIN_PASSED, number that reached it).
    surprise_p35 = 0.0
    surprise_p90 = 1.0
    survivors_g4: list[dict[str, Any]] = []
    band_applied = len(survivors_g3) >= SURPRISE_BAND_MIN_CANDIDATES
    if survivors_g3 and not band_applied:
        s_vals = np.asarray([float(r["surprise"]) for r in survivors_g3], dtype=np.float64)
        surprise_p35 = float(np.percentile(s_vals, SURPRISE_PCT_LOW))
        surprise_p90 = float(np.percentile(s_vals, SURPRISE_PCT_HIGH))
        survivors_g4 = list(survivors_g3)
    elif survivors_g3:
        s_vals = np.asarray([float(r["surprise"]) for r in survivors_g3], dtype=np.float64)
        surprise_p35 = float(np.percentile(s_vals, SURPRISE_PCT_LOW))
        surprise_p90 = float(np.percentile(s_vals, SURPRISE_PCT_HIGH))
        band_rejected: list[dict[str, Any]] = []
        for rec in survivors_g3:
            s = float(rec["surprise"])
            if s < surprise_p35 - 1e-12:
                rec["reason"] = "too_similar"
                rec["reason_label"] = REJECT_REASON_LABELS["too_similar"]
                band_rejected.append(rec)
            elif s > surprise_p90 + 1e-12:
                rec["reason"] = "too_different"
                rec["reason_label"] = REJECT_REASON_LABELS["too_different"]
                band_rejected.append(rec)
            else:
                survivors_g4.append(rec)
        floor_n = min(EARLY_STOP_MIN_PASSED, len(survivors_g3))
        if len(survivors_g4) < floor_n and band_rejected:
            median_s = float(np.median(s_vals))
            band_rejected.sort(key=lambda r: abs(float(r["surprise"]) - median_s))
            for rec in band_rejected[: floor_n - len(survivors_g4)]:
                rec["reason"] = ""
                rec["reason_label"] = ""
                survivors_g4.append(rec)

    # Gate 5: Preference scoring, z-scoring, damping, top-N selection
    accepted_ids: list[Any] = []
    if survivors_g4:
        s_zs = _zscore([float(r["surprise"]) for r in survivors_g4])
        pref_raws: list[float] = []
        uses_auto_list: list[bool] = []
        for rec in survivors_g4:
            cand = rec["_cand"]
            ur = cand.get("user_rating")
            if ur in (1, -1):
                pref_raws.append(float(ur))
                uses_auto_list.append(False)
            else:
                pref_raws.append(float(cand.get("clip_aesthetic", 0.0)))
                uses_auto_list.append(True)
        p_zs = _zscore(pref_raws)

        for rec, sz, pr, pz, is_auto in zip(survivors_g4, s_zs, pref_raws, p_zs, uses_auto_list):
            w_eff = compute_effective_pref_weight(
                pref_strength=pref_strength,
                uses_auto_proxy=is_auto,
                spread_now=spread_now,
                spread_round0=spread_round0,
            )
            final = sz + w_eff * pz
            rec["surprise_z"] = round(sz, 4)
            rec["pref_raw"] = round(pr, 4)
            rec["pref_z"] = round(pz, 4)
            rec["pref_weight"] = round(w_eff, 4)
            rec["final_score"] = round(final, 4)

        survivors_g4.sort(key=lambda r: float(r["final_score"]), reverse=True)
        cap_n = max(0, int(accept_max))
        for rank, rec in enumerate(survivors_g4):
            if rank < cap_n:
                rec["accepted"] = True
                rec["reason"] = "accepted"
                rec["reason_label"] = REJECT_REASON_LABELS["accepted"]
                rec["loss_weight"] = round(
                    compute_synthetic_loss_weight(float(rec["identity_cosine"] or 0.5)), 4
                )
                accepted_ids.append(rec["id"])
            else:
                rec["reason"] = "below_top_n"
                rec["reason_label"] = REJECT_REASON_LABELS["below_top_n"]

    reason_counts: dict[str, int] = {}
    clean_results: list[dict[str, Any]] = []
    for rec in results:
        reason = rec["reason"] or "unknown"
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
        clean_results.append({k: v for k, v in rec.items() if not k.startswith("_")})

    return {
        "results": clean_results,
        "accepted_ids": accepted_ids,
        "passed_gates_count": len(survivors_g4),
        "accepted_count": len(accepted_ids),
        "rejected_count": len(results) - len(accepted_ids),
        "reason_counts": reason_counts,
        "rel_threshold": round(rel_threshold, 4),
        "surprise_p35": round(surprise_p35, 4),
        "surprise_p90": round(surprise_p90, 4),
        "surprise_band_applied": bool(band_applied),
    }


def evaluate_probe_metrics(
    probe_items: Sequence[dict[str, Any]],
    real_centroid: np.ndarray,
) -> dict[str, Any]:
    """Compute identity mean, pass rate (>=0.45), CLIP diversity, sharpness, saturation."""
    centroid = _l2_normalize(real_centroid)
    cosines: list[float] = []
    clip_embs: list[np.ndarray] = []
    sharpnesses: list[float] = []
    saturations: list[float] = []

    for item in probe_items:
        sf = item.get("sface_emb")
        cos = cosine_similarity(sf, centroid) if sf is not None else 0.0
        cosines.append(round(cos, 4))
        if item.get("clip_emb") is not None:
            clip_embs.append(_l2_normalize(item["clip_emb"]))
        sharpnesses.append(float(item.get("sharpness", 0.0)))
        saturations.append(float(item.get("saturation", 0.0)))

    n = len(cosines)
    id_mean = float(np.mean(cosines)) if n else 0.0
    pass_rate = float(sum(1 for c in cosines if c >= IDENTITY_ABS_THRESHOLD) / n) if n else 0.0
    diversity = compute_embedding_spread(clip_embs)
    mean_sharp = float(np.mean(sharpnesses)) if sharpnesses else 0.0
    mean_sat = float(np.mean(saturations)) if saturations else 0.0

    return {
        "identity_mean": round(id_mean, 4),
        "identity_pass_rate": round(pass_rate, 4),
        "diversity": round(diversity, 4),
        "per_probe_cosines": cosines,
        "mean_sharpness": round(mean_sharp, 5),
        "mean_saturation": round(mean_sat, 5),
        "probe_count": n,
    }


def check_rollback(
    *,
    prev_metrics: dict[str, Any],
    curr_metrics: dict[str, Any],
    round0_metrics: dict[str, Any],
    real_image_stats: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Return (should_rollback, reasons) based on the 5 auto-rollback triggers."""
    reasons: list[str] = []

    prev_id = float(prev_metrics.get("identity_mean", 0.0))
    curr_id = float(curr_metrics.get("identity_mean", 0.0))
    if prev_id - curr_id > ROLLBACK_IDENTITY_DROP + 1e-12:
        reasons.append(f"identity_mean dropped by {prev_id - curr_id:.4f} (> 0.02)")

    prev_probes = list(prev_metrics.get("per_probe_cosines") or [])
    curr_probes = list(curr_metrics.get("per_probe_cosines") or [])
    for idx, (p_old, p_new) in enumerate(zip(prev_probes, curr_probes)):
        if float(p_old) - float(p_new) > ROLLBACK_SINGLE_PROBE_DROP + 1e-12:
            reasons.append(
                f"probe #{idx + 1} dropped by {float(p_old) - float(p_new):.4f} (> 0.08)"
            )
            break

    curr_pass = float(curr_metrics.get("identity_pass_rate", 0.0))
    if curr_pass < ROLLBACK_MIN_PASS_RATE - 1e-12:
        reasons.append(f"probe pass rate {curr_pass:.1%} < 80%")

    r0_div = float(round0_metrics.get("diversity", 0.0))
    curr_div = float(curr_metrics.get("diversity", 0.0))
    if r0_div > 1e-12 and curr_div < ROLLBACK_DIVERSITY_RATIO * r0_div - 1e-12:
        reasons.append(
            f"diversity {curr_div:.4f} < 0.90x round 0 ({ROLLBACK_DIVERSITY_RATIO * r0_div:.4f})"
        )

    real_sharp = float(real_image_stats.get("mean_sharpness", 0.0))
    curr_sharp = float(curr_metrics.get("mean_sharpness", 0.0))
    if real_sharp > 1e-12:
        drift_s = abs(curr_sharp - real_sharp) / real_sharp
        if drift_s > ROLLBACK_STYLE_DRIFT + 1e-12:
            reasons.append(f"sharpness drifted {drift_s:.1%} from real set (> 15%)")

    real_sat = float(real_image_stats.get("mean_saturation", 0.0))
    curr_sat = float(curr_metrics.get("mean_saturation", 0.0))
    if real_sat > 1e-12:
        drift_sat = abs(curr_sat - real_sat) / real_sat
        if drift_sat > ROLLBACK_STYLE_DRIFT + 1e-12:
            reasons.append(f"saturation drifted {drift_sat:.1%} from real set (> 15%)")

    return (len(reasons) > 0, reasons)


def check_early_stop(
    history_rounds: Sequence[dict[str, Any]],
    current_passed_count: int,
) -> tuple[bool, str]:
    """Return (should_stop, reason) based on the 3 early-stop triggers."""
    if int(current_passed_count) < EARLY_STOP_MIN_PASSED:
        return True, "fewer_than_4_candidates"

    if len(history_rounds) >= 2:
        if bool(history_rounds[-1].get("rolled_back")) and bool(history_rounds[-2].get("rolled_back")):
            return True, "consecutive_rollbacks"

    if len(history_rounds) >= 2:
        last_two = history_rounds[-2:]
        if all(not bool(r.get("rolled_back")) for r in last_two):
            stagnant = True
            for r in last_two:
                id_gain = float(r.get("identity_gain", 0.0))
                div_gain = float(r.get("diversity_gain_pct", 0.0))
                if not (id_gain < EARLY_STOP_ID_GAIN and div_gain < EARLY_STOP_DIV_GAIN):
                    stagnant = False
                    break
            if stagnant:
                return True, "plateau"

    return False, ""


# ---------------------------------------------------------------------------
# Aux Models Adapter (YuNet + SFace ONNX + CLIP Vision) — HARD-FAIL, no PIL fallback
# ---------------------------------------------------------------------------


def _download_file(url: str, dest: Path, timeout: int = 30) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Plinth/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        if tmp.stat().st_size < 1024:
            raise OSError(f"Downloaded file too small ({tmp.stat().st_size} bytes)")
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


class AuxModelsAdapter:
    """Loads YuNet, SFace ONNX, and CLIP Vision into /workspace/models/aux/.

    HARD-FAILS with AuxModelUnavailableError if any model or runtime library is
    unavailable. Never falls back silently to PIL heuristics.
    """

    def __init__(self, aux_dir: Optional[Path] = None, auto_download: bool = True) -> None:
        self.aux_dir = aux_dir or get_paths()["aux_models"]
        self.auto_download = auto_download
        self._yunet: Any = None
        self._sface: Any = None
        self._clip_model: Any = None
        self._clip_processor: Any = None
        self._clip_pos_emb: Optional[np.ndarray] = None
        self._clip_neg_emb: Optional[np.ndarray] = None

    def ensure_models_ready(self) -> dict[str, str]:
        """Ensure YuNet, SFace, and CLIP Vision are present and loadable; hard-fail otherwise."""
        self.aux_dir.mkdir(parents=True, exist_ok=True)

        try:
            import cv2  # type: ignore
        except Exception as exc:
            raise AuxModelUnavailableError(
                f"OpenCV (cv2) is required for YuNet/SFace identity gates but is not installed: {exc}"
            ) from exc

        yunet_path = self.aux_dir / YUNET_MODEL_FILENAME
        sface_path = self.aux_dir / SFACE_MODEL_FILENAME

        for path, url, label in (
            (yunet_path, YUNET_MODEL_URL, "YuNet face detector"),
            (sface_path, SFACE_MODEL_URL, "SFace face recognizer"),
        ):
            if not path.is_file():
                if not self.auto_download:
                    raise AuxModelUnavailableError(
                        f"Required {label} ONNX model is missing at {path}."
                    )
                try:
                    _download_file(url, path)
                except Exception as exc:
                    raise AuxModelUnavailableError(
                        f"Could not download {label} ONNX model to {path}: {exc}"
                    ) from exc

        try:
            self._yunet = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), 0.7, 0.3, 500)
            self._sface = cv2.FaceRecognizerSF.create(str(sface_path), "")
        except Exception as exc:
            raise AuxModelUnavailableError(
                f"Failed to initialize YuNet/SFace ONNX models from {self.aux_dir}: {exc}"
            ) from exc

        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor  # type: ignore
        except Exception as exc:
            raise AuxModelUnavailableError(
                f"transformers CLIP vision support is required for Experimental Training gates: {exc}"
            ) from exc

        clip_cache = self.aux_dir / "clip-vit-large-patch14"
        hf_token = os.environ.get("HF_TOKEN") or session_secrets.get_hf_token() or None
        try:
            if clip_cache.is_dir() and any(clip_cache.iterdir()):
                self._clip_processor = CLIPProcessor.from_pretrained(
                    CLIP_VISION_MODEL_ID, cache_dir=str(clip_cache), token=hf_token
                )
                self._clip_model = CLIPModel.from_pretrained(
                    CLIP_VISION_MODEL_ID, cache_dir=str(clip_cache), token=hf_token
                )
            elif self.auto_download:
                self._clip_processor = CLIPProcessor.from_pretrained(
                    CLIP_VISION_MODEL_ID,
                    cache_dir=str(clip_cache),
                    token=hf_token,
                )
                self._clip_model = CLIPModel.from_pretrained(
                    CLIP_VISION_MODEL_ID,
                    cache_dir=str(clip_cache),
                    token=hf_token,
                )
            else:
                raise AuxModelUnavailableError(
                    f"Required CLIP vision model is missing at {clip_cache}."
                )
            self._clip_model.eval()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._clip_model.to(device)
            with torch.no_grad():
                inputs = self._clip_processor(
                    text=[
                        "a sharp, well-lit, natural high quality portrait photograph",
                        "a blurry, distorted, ugly, low quality deformed image",
                    ],
                    return_tensors="pt",
                    padding=True,
                ).to(device)
                t_feats = _clip_text_embeds(self._clip_model, inputs).float().cpu().numpy()
                self._clip_pos_emb = _l2_normalize(t_feats[0])
                self._clip_neg_emb = _l2_normalize(t_feats[1])
        except AuxModelUnavailableError:
            raise
        except Exception as exc:
            raise AuxModelUnavailableError(
                f"Could not load CLIP vision model ({CLIP_VISION_MODEL_ID}) in {clip_cache}: {exc}"
            ) from exc

        return {
            "yunet": str(yunet_path),
            "sface": str(sface_path),
            "clip": str(clip_cache),
        }

    def offload_to_cpu(self) -> None:
        """Move auxiliary CLIP vision model off CUDA so the training subprocess gets full VRAM."""
        if self._clip_model is not None:
            try:
                self._clip_model.to("cpu")
            except Exception:
                pass

    def analyze_image(self, img: Image.Image) -> dict[str, Any]:
        """Extract YuNet faces, SFace embedding, CLIP embedding, aesthetic score, 16x16 proxy latent, sharpness/sat."""
        if self._yunet is None or self._sface is None or self._clip_model is None:
            self.ensure_models_ready()
        import cv2  # type: ignore
        import torch

        rgb = img.convert("RGB")
        w, h = rgb.size
        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
        self._yunet.setInputSize((w, h))
        _, faces = self._yunet.detect(bgr)

        boxes: list[tuple[int, int, int, int]] = []
        sface_emb: Optional[np.ndarray] = None
        if faces is not None and len(faces) > 0:
            for row in faces:
                boxes.append((int(row[0]), int(row[1]), int(row[2]), int(row[3])))
            # Identity embedding comes from the largest face; smaller background faces are ignored.
            largest_idx, _ = significant_face_indices(boxes)
            aligned = self._sface.alignCrop(bgr, faces[largest_idx])
            feat = self._sface.feature(aligned)
            sface_emb = _l2_normalize(feat)

        if torch.cuda.is_available():
            cur_dev = next(self._clip_model.parameters()).device
            if cur_dev.type != "cuda":
                self._clip_model.to("cuda")
        device = next(self._clip_model.parameters()).device
        with torch.no_grad():
            inputs = self._clip_processor(images=rgb, return_tensors="pt").to(device)
            c_feat = _clip_image_embeds(self._clip_model, inputs).float().cpu().numpy()[0]
        clip_emb = _l2_normalize(c_feat)
        aesthetic = 0.0
        if self._clip_pos_emb is not None and self._clip_neg_emb is not None:
            aesthetic = float(np.dot(clip_emb, self._clip_pos_emb) - np.dot(clip_emb, self._clip_neg_emb))

        small = np.asarray(rgb.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        latent_16 = _l2_normalize(small.reshape(-1))
        sharp, sat = compute_image_sharpness_and_saturation(rgb)

        return {
            "face_boxes": boxes,
            "image_area": float(w * h),
            "sface_emb": sface_emb,
            "clip_emb": clip_emb,
            "clip_aesthetic": aesthetic,
            "latent_16x16": latent_16,
            "sharpness": sharp,
            "saturation": sat,
        }


# ---------------------------------------------------------------------------
# Single-Worker Generate + Train Adapter (injectable for CPU unit tests)
# ---------------------------------------------------------------------------


def _pair_caption_with_trigger(caption: str, trigger_word: str) -> str:
    """Combine a dataset caption with the project trigger word without duplicating it."""
    cap = (caption or "").strip()
    trig = (trigger_word or "").strip()
    if not trig:
        return cap
    if not cap:
        return trig
    if trig.lower() in cap.lower():
        return cap
    return f"{trig}, {cap}"


def compute_dataset_manifest_hash(items: Sequence[dict[str, Any]]) -> str:
    """Compute a deterministic hash over the resolved dataset files and captions."""
    h = hashlib.sha256()
    for it in items:
        p = Path(it["path"])
        cap = str(it.get("caption") or "").strip()
        try:
            st = p.stat()
            sig = f"{p.name}:{st.st_size}:{st.st_mtime_ns}:{cap}\n"
        except OSError:
            sig = f"{p.name}:0:0:{cap}\n"
        h.update(sig.encode("utf-8"))
    return h.hexdigest()[:32]


def stage_experimental_round_dataset(
    *,
    work_dir: Path,
    real_images: Sequence[Path],
    real_captions: Sequence[str],
    synthetic_items: Sequence[dict[str, Any]],
    rated_pairs: Sequence[dict[str, Any]],
    trigger_word: str = "",
) -> dict[str, Any]:
    """Stage real crops, accepted synthetics, and valid DPO pairs for native_train_worker.py."""
    subset_dir = work_dir / "subset"
    pref_down_dir = work_dir / "pref_down"
    if subset_dir.exists():
        shutil.rmtree(subset_dir)
    if pref_down_dir.exists():
        shutil.rmtree(pref_down_dir)
    subset_dir.mkdir(parents=True, exist_ok=True)

    sample_weights: dict[str, float] = {}
    paired_captions: list[str] = []
    real_staged = 0
    syn_staged = 0

    for i, raw_path in enumerate(real_images):
        src = Path(raw_path)
        if not src.is_file():
            raise RuntimeError(f"Real training image not found on disk: {src}")
        ext = src.suffix.lower() if src.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS else ".png"
        fname = f"real_{i:04d}{ext}"
        dst = subset_dir / fname
        shutil.copy2(src, dst)
        raw_cap = real_captions[i] if i < len(real_captions) else ""
        cap = _pair_caption_with_trigger(raw_cap, trigger_word)
        paired_captions.append(cap)
        (subset_dir / f"real_{i:04d}.txt").write_text(cap, encoding="utf-8")
        sample_weights[fname] = 1.0
        real_staged += 1

    for i, item in enumerate(synthetic_items):
        src = Path(str(item.get("path") or ""))
        if not src.is_file():
            continue
        ext = src.suffix.lower() if src.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS else ".png"
        fname = f"syn_{i:04d}{ext}"
        dst = subset_dir / fname
        shutil.copy2(src, dst)
        cap = _pair_caption_with_trigger(str(item.get("prompt") or ""), trigger_word)
        (subset_dir / f"syn_{i:04d}.txt").write_text(cap, encoding="utf-8")
        raw_w = float(item.get("loss_weight") if item.get("loss_weight") is not None else 0.5)
        sample_weights[fname] = round(max(0.05, min(0.5, raw_w)), 4)
        syn_staged += 1

    if real_staged == 0:
        raise RuntimeError("No real training images could be staged for this round.")

    # Filter rated DPO pairs to those with both winner and loser files present on disk
    valid_pairs: list[dict[str, Any]] = []
    for p in rated_pairs:
        w_src = Path(str(p.get("winner_path") or ""))
        l_src = Path(str(p.get("loser_path") or ""))
        if w_src.is_file() and l_src.is_file():
            valid_pairs.append(dict(p))

    staged_dpo_pairs: list[dict[str, Any]] = []
    use_dpo = len(valid_pairs) >= MIN_DPO_RATED_PAIRS
    if use_dpo:
        pref_down_dir.mkdir(parents=True, exist_ok=True)
        for idx, p in enumerate(valid_pairs):
            w_src = Path(str(p["winner_path"]))
            l_src = Path(str(p["loser_path"]))
            w_ext = w_src.suffix.lower() if w_src.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS else ".png"
            l_ext = l_src.suffix.lower() if l_src.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS else ".png"
            w_name = f"dpo_w_{idx:04d}{w_ext}"
            l_name = f"dpo_l_{idx:04d}{l_ext}"
            w_dst = subset_dir / w_name
            l_dst = pref_down_dir / l_name
            shutil.copy2(w_src, w_dst)
            shutil.copy2(l_src, l_dst)
            cap = _pair_caption_with_trigger(str(p.get("caption") or ""), trigger_word)
            (subset_dir / f"dpo_w_{idx:04d}.txt").write_text(cap, encoding="utf-8")
            (pref_down_dir / f"dpo_l_{idx:04d}.txt").write_text(cap, encoding="utf-8")
            sample_weights[w_name] = 1.0
            staged_dpo_pairs.append(
                {
                    "prompt_hash": str(p.get("prompt_hash") or ""),
                    "winner_path": str(w_dst),
                    "loser_path": str(l_dst),
                    "caption": cap,
                    "winner_sha256": str(p.get("winner_sha256") or ""),
                    "loser_sha256": str(p.get("loser_sha256") or ""),
                }
            )

    return {
        "subset_dir": subset_dir,
        "pref_down_dir": pref_down_dir,
        "sample_weights": sample_weights,
        "paired_captions": paired_captions,
        "real_count": real_staged,
        "synthetic_count": syn_staged,
        "use_dpo": use_dpo,
        "staged_dpo_pairs": staged_dpo_pairs,
    }


def build_experimental_train_round_config(
    *,
    run_id: str,
    round_idx: int,
    checkpoint_path: Path,
    starting_lora_path: Optional[Path],
    start_mode: str,
    subset_dir: Path,
    train_output_dir: Path,
    out_lora_stem: str,
    sample_weights: dict[str, float],
    staged_dpo_pairs: Sequence[dict[str, Any]],
    manifest_hash: str,
    dataset_sha: str,
    dim: int,
    alpha: int,
    stop_flag_path: Path,
    pref_manifest_path: Optional[Path] = None,
    resolution_width: int = 832,
    resolution_height: int = 1152,
) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
    """Build native_train_worker.py config and optional preference_manifest.json for one round."""
    has_starting = bool(starting_lora_path and starting_lora_path.is_file())
    use_dpo = len(staged_dpo_pairs) >= MIN_DPO_RATED_PAIRS
    train_te = (start_mode == "scratch" and round_idx == 0 and not has_starting and not use_dpo)
    model_family = detect_checkpoint_family(checkpoint_path)

    pref_manifest: Optional[dict[str, Any]] = None
    if has_starting or use_dpo:
        pref_manifest = {
            "mode": "continue" if has_starting else "new",
            "starting_lora_path": str(starting_lora_path) if has_starting else "",
            "output_name": out_lora_stem,
            "manifest_hash": manifest_hash,
            "pairs": list(staged_dpo_pairs) if use_dpo else [],
            "replay_cropped_dir": "",
            "replay_ratio": 0.0,
        }

    worker_cfg: dict[str, Any] = {
        "slug": f"{run_id}_r{round_idx:02d}",
        "output_name": out_lora_stem,
        "base_model_path": str(checkpoint_path),
        "vae_path": "",
        "model_family": model_family,
        "subset_dir": str(subset_dir),
        "output_dir": str(train_output_dir),
        "train_cache_dir": str(get_paths()["train_cache"]),
        "dataset_sha256": dataset_sha,
        "resolution_width": int(resolution_width),
        "resolution_height": int(resolution_height),
        "enable_bucket": True,
        "bucket_no_upscale": False,
        "repeats": 1,
        "epochs": 1,
        "max_train_steps": DEFAULT_STEPS_PER_ROUND,
        "batch_size": 1,
        "grad_accum_steps": DEFAULT_EFFECTIVE_BATCH,
        "save_every_n_epochs": 9999,
        "sample_every_n_epochs": 0,
        "sample_prompts": [],
        "network_dim": int(dim),
        "network_alpha": int(alpha),
        "use_locon": False,
        "unet_lr": DEFAULT_UNET_LR,
        "text_encoder_lr": 1e-5 if train_te else 0.0,
        "te_freeze_ratio": 0.5 if train_te else 0.0,
        "lr_scheduler": "cosine",
        "lr_warmup_percent": 10.0,
        "ema_decay": DEFAULT_EMA_DECAY,
        "loss_type": "huber",
        "huber_schedule": "snr",
        "huber_c": DEFAULT_HUBER_C,
        "min_snr_gamma": DEFAULT_MIN_SNR_GAMMA,
        "ip_noise_gamma": DEFAULT_IP_NOISE_GAMMA,
        "enable_face_loss_mask": True,
        "face_loss_weight": DEFAULT_FACE_MASK_WEIGHT,
        "training_goal": "person",
        "seed": derive_candidate_seed(run_id, round_idx, 999),
        "stop_flag_path": str(stop_flag_path),
        "sample_weights": dict(sample_weights),
        "preference_manifest_path": str(pref_manifest_path) if (pref_manifest is not None and pref_manifest_path is not None) else "",
    }
    return worker_cfg, pref_manifest



def _decode_latents_fp32(pipe: Any, latents: Any) -> Image.Image:
    """Decode bf16 UNet latents with the fp32 VAE and return a PIL image."""
    import torch

    vae = pipe.vae
    lat = latents.to(device=vae.device, dtype=vae.dtype)
    cfg = vae.config
    mean = getattr(cfg, "latents_mean", None)
    std = getattr(cfg, "latents_std", None)
    if mean is not None and std is not None:
        m = torch.tensor(mean).view(1, -1, 1, 1).to(lat.device, lat.dtype)
        sd = torch.tensor(std).view(1, -1, 1, 1).to(lat.device, lat.dtype)
        lat = lat * sd / cfg.scaling_factor + m
    else:
        lat = lat / cfg.scaling_factor
    with torch.no_grad():
        img = vae.decode(lat, return_dict=False)[0]
    return pipe.image_processor.postprocess(img.float(), output_type="pil")[0]


class ExperimentalWorkerAdapter:
    """Single-worker adapter combining diffusers generation and native_train_worker.py training.

    Releases the generation pipeline and CLIP vision model from CUDA before launching
    native_train_worker.py so training has full GPU VRAM, then restores them on demand.
    """

    def __init__(
        self,
        aux: Optional[AuxModelsAdapter] = None,
        train_python_bin: Optional[str] = None,
        train_worker_script: Optional[Path] = None,
    ) -> None:
        self.aux = aux or AuxModelsAdapter()
        self._train_python_bin = train_python_bin
        self._train_worker_script = train_worker_script
        self._pipe: Any = None
        self._pipe_ckpt: Optional[str] = None
        self._pipe_on_cuda: bool = False

    def ensure_ready(self) -> None:
        self.aux.ensure_models_ready()

    def analyze_image(self, img: Image.Image) -> dict[str, Any]:
        return self.aux.analyze_image(img)

    def release_gpu_for_training(self) -> None:
        """Move cached generation/CLIP models off CUDA before spawning native_train_worker.py."""
        if self._pipe is not None and self._pipe_on_cuda:
            try:
                self._pipe.to("cpu")
            except Exception:
                pass
            self._pipe_on_cuda = False
        self.aux.offload_to_cpu()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def generate_image(
        self,
        *,
        checkpoint_path: Path,
        lora_path: Optional[Path],
        lora_weight: float,
        spec: dict[str, Any],
        offload_unet: bool,
    ) -> Image.Image:
        """Generate one candidate or probe image using diffusers SDXL inside the GPU worker."""
        import torch
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline  # type: ignore

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for Experimental Training image generation.")

        pipe = self._pipe
        if pipe is None or self._pipe_ckpt != str(checkpoint_path):
            pipe = StableDiffusionXLPipeline.from_single_file(
                str(checkpoint_path),
                torch_dtype=torch.bfloat16,
                use_safetensors=True,
            )
            pipe.vae.to(dtype=torch.float32)
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config,
                use_karras_sigmas=(spec.get("scheduler") == "karras"),
            )
            pipe.to("cuda")
            self._pipe = pipe
            self._pipe_ckpt = str(checkpoint_path)
            self._pipe_on_cuda = True
        elif not self._pipe_on_cuda:
            pipe.to("cuda")
            self._pipe_on_cuda = True
        elif offload_unet:
            pipe.unet.to("cuda")

        lora_loaded = False
        lora_fused = False
        try:
            if lora_path and lora_path.is_file():
                pipe.unload_lora_weights()
                pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)
                lora_loaded = True
                if hasattr(pipe, "fuse_lora"):
                    try:
                        pipe.fuse_lora(lora_scale=float(lora_weight))
                        lora_fused = True
                    except Exception:
                        if hasattr(pipe, "set_adapters"):
                            pipe.set_adapters(["default_0"], adapter_weights=[float(lora_weight)])

            gen = torch.Generator(device="cuda").manual_seed(int(spec["seed"]))
            latents = pipe(
                prompt=spec["prompt"],
                negative_prompt=spec["negative_prompt"],
                width=int(spec["width"]),
                height=int(spec["height"]),
                num_inference_steps=int(spec["steps"]),
                guidance_scale=float(spec["cfg"]),
                generator=gen,
                output_type="latent",
            ).images
            out = _decode_latents_fp32(pipe, latents)
        finally:
            if lora_fused and hasattr(pipe, "unfuse_lora"):
                try:
                    pipe.unfuse_lora()
                except Exception:
                    pass
            if lora_loaded and hasattr(pipe, "unload_lora_weights"):
                try:
                    pipe.unload_lora_weights()
                except Exception:
                    pass
            if offload_unet:
                try:
                    pipe.unet.to("cpu")
                    torch.cuda.empty_cache()
                except Exception:
                    pass

        return out

    def train_round(
        self,
        *,
        run_id: str,
        round_idx: int,
        checkpoint_path: Path,
        starting_lora_path: Optional[Path],
        start_mode: str,
        real_images: Sequence[Path],
        synthetic_items: Sequence[dict[str, Any]],
        out_lora_path: Path,
        out_resume_path: Path,
        manifest_hash: str,
        rated_pairs: Sequence[dict[str, Any]],
        offload_unet: bool,
        real_captions: Optional[Sequence[str]] = None,
        trigger_word: str = "",
        dataset_manifest_hash: str = "",
        on_step: Optional[Callable[[int, int], None]] = None,
        stop_event: Optional[threading.Event] = None,
    ) -> dict[str, Any]:
        """Run one round of LoRA training via Plinth's native_train_worker.py."""
        _ = offload_unet  # Always release generation pipeline from CUDA before launching trainer
        if not checkpoint_path.is_file():
            raise RuntimeError(f"Base checkpoint not found for training: {checkpoint_path}")

        dim, alpha = 32, 16
        if starting_lora_path and starting_lora_path.is_file():
            starting_state, _ = load_kohya_lora_safetensors(starting_lora_path)
            inf_dim, inf_alpha = infer_lora_dim_alpha_from_state(starting_state)
            if inf_dim:
                dim = inf_dim
            if inf_alpha:
                alpha = inf_alpha

        work_dir = out_lora_path.parent / f".train_r{round_idx:02d}"
        train_output_dir = work_dir / "output"
        train_output_dir.mkdir(parents=True, exist_ok=True)
        out_lora_path.parent.mkdir(parents=True, exist_ok=True)

        staged = stage_experimental_round_dataset(
            work_dir=work_dir,
            real_images=real_images,
            real_captions=list(real_captions or []),
            synthetic_items=synthetic_items,
            rated_pairs=rated_pairs,
            trigger_word=trigger_word,
        )
        paired_captions = staged["paired_captions"]
        if dataset_manifest_hash:
            ds_sha = dataset_manifest_hash[:16]
        else:
            ds_sha = compute_dataset_manifest_hash(
                [
                    {"path": real_images[i], "caption": paired_captions[i]}
                    for i in range(len(real_images))
                ]
            )[:16]

        cache_key = compute_latent_cache_key(
            dataset_sha=ds_sha,
            vae_fp=checkpoint_path.name,
            target_w=832,
            target_h=1152,
            enable_bucket=True,
            bucket_no_upscale=False,
            max_bucket_area=0,
            enable_face_loss_mask=True,
            face_loss_weight=DEFAULT_FACE_MASK_WEIGHT,
            pref_manifest_hash=manifest_hash,
            exp_round=round_idx,
        )

        round_stop_flag = work_dir / "stop.flag"
        round_stop_flag.unlink(missing_ok=True)
        pref_manifest_path = work_dir / "preference_manifest.json"
        worker_cfg, pref_manifest = build_experimental_train_round_config(
            run_id=run_id,
            round_idx=round_idx,
            checkpoint_path=checkpoint_path,
            starting_lora_path=starting_lora_path,
            start_mode=start_mode,
            subset_dir=staged["subset_dir"],
            train_output_dir=train_output_dir,
            out_lora_stem=out_lora_path.stem,
            sample_weights=staged["sample_weights"],
            staged_dpo_pairs=staged["staged_dpo_pairs"],
            manifest_hash=manifest_hash,
            dataset_sha=ds_sha,
            dim=dim,
            alpha=alpha,
            stop_flag_path=round_stop_flag,
            pref_manifest_path=pref_manifest_path,
        )
        if pref_manifest is not None:
            pref_manifest_path.write_text(json.dumps(pref_manifest, indent=2), encoding="utf-8")
        else:
            pref_manifest_path.unlink(missing_ok=True)

        cfg_path = work_dir / "native_train_config.json"
        cfg_path.write_text(json.dumps(worker_cfg, indent=2), encoding="utf-8")

        self.release_gpu_for_training()

        py_bin = self._train_python_bin or sys.executable or find_native_python()
        worker_script = (
            self._train_worker_script
            or (Path(__file__).resolve().parent / "native_train_worker.py")
        )
        cmd = [py_bin, "-u", str(worker_script), "--config", str(cfg_path)]
        env = _build_worker_env(include_hf_token=True)

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        done_watching = threading.Event()
        if stop_event is not None:
            def _relay_stop() -> None:
                while not done_watching.is_set():
                    if stop_event.is_set():
                        try:
                            round_stop_flag.write_text("stop\n", encoding="utf-8")
                        except OSError:
                            pass
                        return
                    done_watching.wait(0.25)

            watcher = threading.Thread(target=_relay_stop, daemon=True)
            watcher.start()

        tail_lines: list[str] = []
        worker_error = ""
        last_step = 0
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if line.startswith("PLINTH_EVENT:"):
                        try:
                            ev = json.loads(line[len("PLINTH_EVENT:"):])
                        except Exception:
                            continue
                        etype = str(ev.get("event") or "")
                        if etype == "step":
                            cur = int(ev.get("step") or 0)
                            tot = int(ev.get("total_steps") or DEFAULT_STEPS_PER_ROUND)
                            last_step = cur
                            if on_step:
                                on_step(cur, tot)
                        elif etype == "error":
                            worker_error = str(ev.get("message") or ev.get("error") or "Native trainer error.")
                        elif etype == "completed":
                            last_step = int(ev.get("step") or last_step)
                    elif line:
                        tail_lines.append(line)
                        if len(tail_lines) > 30:
                            tail_lines.pop(0)
            rc = proc.wait()
        finally:
            done_watching.set()

        if rc != 0:
            detail = worker_error or (tail_lines[-1] if tail_lines else f"exit code {rc}")
            raise RuntimeError(f"Round {round_idx} native LoRA training failed: {detail}")

        expected_lora = train_output_dir / f"{out_lora_path.stem}.safetensors"
        produced_lora: Optional[Path] = expected_lora if expected_lora.is_file() else None
        if produced_lora is None and stop_event is not None and stop_event.is_set():
            partials = sorted(train_output_dir.glob(f"{out_lora_path.stem}-step*.safetensors"))
            if partials:
                produced_lora = partials[-1]

        if produced_lora is None or produced_lora.stat().st_size == 0:
            raise RuntimeError(
                f"Round {round_idx} native LoRA training exited cleanly but did not produce {expected_lora.name}."
            )

        shutil.copy2(produced_lora, out_lora_path)

        produced_resume = train_output_dir / "resume_state.pt"
        if not produced_resume.is_file() or produced_resume.stat().st_size == 0:
            raise RuntimeError(
                f"Round {round_idx} native LoRA training did not produce resume_state.pt."
            )
        shutil.copy2(produced_resume, out_resume_path)

        use_dpo = bool(staged["use_dpo"])
        train_te = float(worker_cfg["text_encoder_lr"]) > 0.0
        return {
            "cache_key": cache_key,
            "dim": dim,
            "alpha": alpha,
            "train_te": train_te,
            "use_dpo": use_dpo,
            "dpo_beta": DEFAULT_DPO_BETA if use_dpo else 0.0,
            "sft_lambda": DEFAULT_SFT_LAMBDA if use_dpo else 0.0,
            "steps": last_step or DEFAULT_STEPS_PER_ROUND,
            "real_count": staged["real_count"],
            "synthetic_count": staged["synthetic_count"],
            "dpo_pairs_count": len(staged["staged_dpo_pairs"]),
            "ema_decay": DEFAULT_EMA_DECAY,
            "unet_lr": DEFAULT_UNET_LR,
            "huber_c": DEFAULT_HUBER_C,
            "min_snr_gamma": DEFAULT_MIN_SNR_GAMMA,
            "ip_noise_gamma": DEFAULT_IP_NOISE_GAMMA,
            "face_mask_weight": DEFAULT_FACE_MASK_WEIGHT,
            "captions_count": sum(1 for c in paired_captions if c),
            "config_path": str(cfg_path),
        }


# ---------------------------------------------------------------------------
# GPU Subprocess Dependency Self-Check
# ---------------------------------------------------------------------------

_GPU_DEPS_CACHE: dict[str, Any] = {"ts": 0.0, "python": "", "result": None}
_GPU_DEPS_CACHE_TTL_SEC = 30.0


def _build_worker_env(include_hf_token: bool = False) -> dict[str, str]:
    """Build subprocess environment with PLINTH_NATIVE_EXTRAS and repo root on PYTHONPATH."""
    paths = get_paths()
    extras_str = str(paths["native_extras"])
    repo_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PLINTH_NATIVE_EXTRAS"] = extras_str
    parts = [extras_str, repo_root]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    if include_hf_token:
        hf_tok = session_secrets.get_hf_token()
        if hf_tok:
            env["HF_TOKEN"] = hf_tok
    return env


def check_experimental_gpu_deps(
    *,
    force: bool = False,
    python_bin: Optional[str] = None,
) -> dict[str, Any]:
    """Probe the GPU Python interpreter for cv2, torch, diffusers, and transformers."""
    py_bin = python_bin or find_native_python()
    now = time.monotonic()
    cached = _GPU_DEPS_CACHE.get("result")
    if (
        not force
        and cached is not None
        and _GPU_DEPS_CACHE.get("python") == py_bin
        and cached.get("ok") is True
        and (now - float(_GPU_DEPS_CACHE.get("ts") or 0.0)) < _GPU_DEPS_CACHE_TTL_SEC
    ):
        return dict(cached)

    probe_code = (
        "import importlib, json\n"
        "mods = ['cv2', 'torch', 'diffusers', 'transformers']\n"
        "deps = {}\n"
        "errors = {}\n"
        "for m in mods:\n"
        "    try:\n"
        "        importlib.import_module(m)\n"
        "        deps[m] = True\n"
        "    except Exception as exc:\n"
        "        deps[m] = False\n"
        "        errors[m] = str(exc)\n"
        "print(json.dumps({'deps': deps, 'errors': errors}))\n"
    )
    env = _build_worker_env(include_hf_token=False)
    deps: dict[str, bool] = {m: False for m in REQUIRED_GPU_DEPS}
    errors: dict[str, str] = {}
    try:
        proc = subprocess.run(
            [py_bin, "-c", probe_code],
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
        )
        raw_out = (proc.stdout or "").strip().splitlines()
        if raw_out:
            parsed = json.loads(raw_out[-1])
            for m in REQUIRED_GPU_DEPS:
                deps[m] = bool((parsed.get("deps") or {}).get(m, False))
            errors = dict(parsed.get("errors") or {})
        else:
            err_msg = (proc.stderr or f"probe exited with code {proc.returncode}").strip()
            for m in REQUIRED_GPU_DEPS:
                errors[m] = err_msg
    except Exception as exc:
        for m in REQUIRED_GPU_DEPS:
            errors[m] = str(exc)

    missing = [m for m in REQUIRED_GPU_DEPS if not deps.get(m, False)]
    result = {
        "ok": len(missing) == 0,
        "python": py_bin,
        "deps": deps,
        "missing": missing,
        "errors": errors,
    }
    _GPU_DEPS_CACHE["ts"] = now
    _GPU_DEPS_CACHE["python"] = py_bin
    _GPU_DEPS_CACHE["result"] = result
    return dict(result)


# ---------------------------------------------------------------------------
# Dataset & Options Discovery
# ---------------------------------------------------------------------------


def _list_images_in_dir(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
    )


def _read_caption_file(img_path: Path, fallback: str = "") -> str:
    txt_path = img_path.with_suffix(".txt")
    if txt_path.is_file():
        try:
            text = txt_path.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text
        except OSError:
            pass
    return (fallback or "").strip()


def _resolve_snapshot_dir(snapshot_id: str) -> Path:
    safe = Path(snapshot_id).name
    if not safe or safe in (".", "..") or "/" in snapshot_id or "\\" in snapshot_id:
        raise ValueError("Invalid dataset snapshot id.")
    snap_root = get_paths()["datasets"].resolve()
    sdir = (snap_root / safe).resolve()
    try:
        sdir.relative_to(snap_root)
    except Exception as exc:
        raise ValueError("Invalid dataset snapshot id.") from exc
    if not sdir.is_dir():
        raise ValueError(f"Saved dataset snapshot '{snapshot_id}' not found.")
    return sdir


def _resolve_snapshot_image_dir(sdir: Path) -> Path:
    for cand in (sdir / "dataset", sdir / "cropped", sdir / "images", sdir):
        if _list_images_in_dir(cand):
            return cand
    return sdir / "dataset"


def resolve_snapshot_thumbnail(snapshot_id: str, filename: str) -> Path:
    """Safely resolve a thumbnail image file inside a saved pod dataset snapshot."""
    sdir = _resolve_snapshot_dir(snapshot_id)
    safe_file = Path(filename).name
    if not safe_file or safe_file != filename or "/" in filename or "\\" in filename or safe_file in (".", ".."):
        raise ValueError("Invalid snapshot image filename.")
    if Path(safe_file).suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError("Unsupported snapshot image type.")
    img_dir = _resolve_snapshot_image_dir(sdir).resolve()
    target = (img_dir / safe_file).resolve()
    try:
        target.relative_to(img_dir)
    except Exception as exc:
        raise ValueError("Invalid snapshot thumbnail path.") from exc
    if not target.is_file():
        raise FileNotFoundError("Snapshot image not found.")
    return target


def resolve_dataset_items(dataset_kind: str, dataset_id: str) -> dict[str, Any]:
    """Resolve cropped training images, captions, trigger word, and manifest hash."""
    kind = (dataset_kind or "project").strip().lower()
    did = (dataset_id or "").strip()
    if not did:
        raise ValueError("Choose a dataset to continue.")

    if kind == "project":
        project = project_store.load_project(did)
        if not project:
            raise ValueError(f"Trainer project '{did}' not found.")
        cropped_raw = str(project.get("cropped_dir") or "").strip()
        cdir = Path(cropped_raw) if cropped_raw else None
        if cdir is None or not cdir.is_dir():
            raise ValueError("Apply crops in LoRA Trainer Step 2 first.")

        trigger = str(project.get("trigger_word") or did).strip()
        label = str(project.get("name") or did).strip()

        items: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for entry in (project.get("images") or []):
            if not isinstance(entry, dict):
                continue
            cfname = str(entry.get("cropped_filename") or "").strip()
            if not cfname or cfname in seen_names:
                continue
            fpath = cdir / cfname
            if not fpath.is_file() or fpath.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
                continue
            seen_names.add(cfname)
            cap = _read_caption_file(fpath, fallback=str(entry.get("caption") or ""))
            items.append(
                {
                    "path": fpath,
                    "caption": cap,
                    "image_id": str(entry.get("id") or ""),
                    "filename": cfname,
                }
            )

        items.sort(key=lambda it: (str(it["filename"]).lower(), str(it["image_id"])))
        if not items:
            raise ValueError("Apply crops in LoRA Trainer Step 2 first.")

        return {
            "items": items,
            "trigger_word": trigger,
            "label": label,
            "manifest_hash": compute_dataset_manifest_hash(items),
        }

    if kind == "snapshot":
        sdir = _resolve_snapshot_dir(did)
        img_dir = _resolve_snapshot_image_dir(sdir)
        img_paths = _list_images_in_dir(img_dir)

        trigger = did
        label = did
        manifest_caps: dict[str, str] = {}

        manifest_path = sdir / "dataset_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                proj_meta = manifest.get("project") if isinstance(manifest.get("project"), dict) else {}
                trigger = str(proj_meta.get("trigger_word") or manifest.get("trigger_word") or did).strip()
                label = str(manifest.get("snapshot_name") or proj_meta.get("name") or did).strip()
                for im in (manifest.get("images") or []):
                    if isinstance(im, dict):
                        fn = str(im.get("cropped_filename") or im.get("filename") or "").strip()
                        if fn:
                            manifest_caps[fn] = str(im.get("caption_raw") or im.get("caption") or "").strip()
            except Exception as exc:
                logger.warning("Failed reading snapshot manifest for %s: %s", did, exc)
        else:
            meta_path = sdir / "meta.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    trigger = str(meta.get("trigger_word") or did).strip()
                    label = str(meta.get("name") or did).strip()
                except Exception as exc:
                    logger.warning("Failed reading snapshot meta.json for %s: %s", did, exc)

        items = [
            {
                "path": p,
                "caption": _read_caption_file(p, fallback=manifest_caps.get(p.name, "")),
                "image_id": p.name,
                "filename": p.name,
            }
            for p in img_paths
        ]
        if not items:
            raise ValueError(f"Saved dataset snapshot '{did}' contains no images.")

        return {
            "items": items,
            "trigger_word": trigger,
            "label": label,
            "manifest_hash": compute_dataset_manifest_hash(items),
        }

    raise ValueError(f"Unsupported dataset kind: {dataset_kind}")



def _clip_image_embeds(model: Any, inputs: Any) -> Any:
    """Projected CLIP image embeddings; independent of the transformers return type."""
    out = model.vision_model(pixel_values=inputs["pixel_values"])
    pooled = out.pooler_output if hasattr(out, "pooler_output") else out[1]
    return model.visual_projection(pooled)


def _clip_text_embeds(model: Any, inputs: Any) -> Any:
    """Projected CLIP text embeddings; independent of the transformers return type."""
    out = model.text_model(
        input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask")
    )
    pooled = out.pooler_output if hasattr(out, "pooler_output") else out[1]
    return model.text_projection(pooled)

def resolve_dataset_images(dataset_kind: str, dataset_id: str) -> tuple[list[Path], str, str]:
    """Resolve real training images and trigger word for a project or pod snapshot."""
    info = resolve_dataset_items(dataset_kind, dataset_id)
    return [Path(it["path"]) for it in info["items"]], str(info["trigger_word"]), str(info["label"])


def validate_dataset_photo_count(count: int) -> Optional[str]:
    """Return a plain-English validation message if count is outside [10, 50], else None."""
    if count < MIN_DATASET_PHOTOS:
        return f"This dataset has {count} photos. Experimental Training needs at least {MIN_DATASET_PHOTOS}."
    if count > MAX_DATASET_PHOTOS:
        return (
            f"This dataset has {count} photos. Use {MAX_DATASET_PHOTOS} or fewer, "
            f"or use LoRA Trainer for larger sets."
        )
    return None


def _read_recommended_best_epoch(output_dir: Path) -> Optional[int]:
    """Read SFace Auto Best-Epoch recommendation from <project>/output/epoch_scores.json."""
    scores_file = output_dir / "epoch_scores.json"
    if not scores_file.is_file():
        return None
    try:
        sdata = json.loads(scores_file.read_text(encoding="utf-8"))
        if sdata.get("recommended_best_epoch") is not None:
            return int(sdata["recommended_best_epoch"])
        scores = sdata.get("scores")
        if isinstance(scores, dict) and scores:
            best_k = max(scores.keys(), key=lambda k: float(scores[k]))
            return int(best_k)
    except Exception as exc:
        logger.warning("Could not parse epoch_scores.json in %s: %s", output_dir, exc)
    return None


def _list_trained_project_loras(seen_paths: set[str]) -> list[dict[str, Any]]:
    """Discover trained LoRAs saved in Trainer project output folders, with best-match first."""
    found: list[dict[str, Any]] = []
    try:
        projects = project_store.list_projects()
    except Exception as exc:
        logger.warning("Failed listing projects for LoRA discovery: %s", exc)
        return found

    for proj in projects:
        try:
            slug = str(proj.get("slug") or "").strip()
            if not slug:
                continue
            proj_name = str(proj.get("name") or slug).strip()
            out_dir = project_store.project_dir(slug) / "output"
            if not out_dir.is_dir():
                continue
            best_epoch = _read_recommended_best_epoch(out_dir)
            ep_re = re.compile(rf"^{re.escape(slug)}-(\d{{6}})\.safetensors$")
            sf_files = sorted(
                (p for p in out_dir.glob("*.safetensors") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            max_ep = 0
            for sf in sf_files:
                m = ep_re.match(sf.name)
                if m:
                    max_ep = max(max_ep, int(m.group(1)))

            for sf in sf_files:
                try:
                    rp = str(sf.resolve())
                    if rp in seen_paths:
                        continue
                    seen_paths.add(rp)
                    fam = str(
                        detect_model_family(path=sf, filename=sf.name).get("family")
                        or proj.get("model_family")
                        or "sdxl"
                    ).lower()
                    m = ep_re.match(sf.name)
                    ep_num: Optional[int] = int(m.group(1)) if m else None
                    if ep_num is None and sf.name == f"{slug}.safetensors" and max_ep > 0:
                        ep_num = max_ep + 1
                    is_best = bool(best_epoch is not None and ep_num is not None and ep_num == best_epoch)
                    if ep_num is not None and m:
                        base_label = f"{proj_name} · Epoch {ep_num}"
                    elif "ema" in sf.stem.lower():
                        base_label = f"{proj_name} · {sf.stem} (EMA)"
                    else:
                        base_label = f"{proj_name} · {sf.stem}"
                    display_label = f"★ {base_label} (Best match)" if is_best else base_label
                    found.append(
                        {
                            "name": display_label,
                            "filename": sf.name,
                            "path": rp,
                            "model_family": fam,
                            "source": "project",
                            "project_slug": slug,
                            "project_name": proj_name,
                            "epoch": ep_num,
                            "is_best_match": is_best,
                            "_mtime": sf.stat().st_mtime,
                        }
                    )
                except Exception as exc:
                    logger.warning("Skipping unreadable project LoRA %s: %s", sf, exc)
        except Exception as exc:
            logger.warning("Skipping project during LoRA discovery: %s", exc)

    found.sort(
        key=lambda item: (
            0 if item.get("is_best_match") else 1,
            -float(item.get("_mtime") or 0.0),
            str(item.get("filename") or ""),
        )
    )
    for item in found:
        item.pop("_mtime", None)
    return found


def list_experimental_options() -> dict[str, Any]:
    """Gather datasets, LoRAs, checkpoints + detected families, VRAM defaults, GPU deps, and ratings."""
    paths = get_paths()

    projects_out: list[dict[str, Any]] = []
    try:
        raw_projects = project_store.list_projects()
    except Exception as exc:
        logger.warning("Failed listing projects for Experimental options: %s", exc)
        raw_projects = []

    for proj in raw_projects:
        try:
            slug = str(proj.get("slug") or "").strip()
            if not slug:
                continue
            fallback_label = str(proj.get("name") or slug).strip()
            fallback_trigger = str(proj.get("trigger_word") or slug).strip()
            try:
                ds_info = resolve_dataset_items("project", slug)
                items = ds_info["items"]
                trigger = ds_info["trigger_word"]
                label = ds_info["label"]
                thumbs = [
                    f"/api/projects/{slug}/images/{it['image_id']}/cropped"
                    for it in items[:8]
                    if it.get("image_id")
                ]
                projects_out.append(
                    {
                        "id": slug,
                        "kind": "project",
                        "name": label,
                        "trigger_word": trigger,
                        "image_count": len(items),
                        "thumbnails": thumbs,
                        "needs_crops": False,
                    }
                )
            except ValueError as exc:
                if "Apply crops in LoRA Trainer Step 2 first." in str(exc):
                    projects_out.append(
                        {
                            "id": slug,
                            "kind": "project",
                            "name": fallback_label,
                            "trigger_word": fallback_trigger,
                            "image_count": 0,
                            "thumbnails": [],
                            "needs_crops": True,
                            "error": str(exc),
                        }
                    )
                else:
                    logger.warning("Skipping project '%s' in Experimental options: %s", slug, exc)
        except Exception as exc:
            logger.warning("Skipping broken project entry in Experimental options: %s", exc)

    snapshots_out: list[dict[str, Any]] = []
    try:
        raw_snapshots = list_pod_snapshots()
    except Exception as exc:
        logger.warning("Failed listing snapshots for Experimental options: %s", exc)
        raw_snapshots = []

    for snap in raw_snapshots:
        try:
            sid = str(snap.get("id") or snap.get("slug") or "").strip()
            if not sid:
                continue
            try:
                ds_info = resolve_dataset_items("snapshot", sid)
                items = ds_info["items"]
                trigger = ds_info["trigger_word"]
                label = ds_info["label"]
                thumbs = [
                    f"/api/experimental/snapshot-thumb/{sid}/{it['filename']}"
                    for it in items[:8]
                ]
            except Exception as exc:
                logger.warning("Could not inspect snapshot '%s' images: %s", sid, exc)
                items, trigger, label, thumbs = [], sid, str(snap.get("name") or sid), []
            snapshots_out.append(
                {
                    "id": sid,
                    "kind": "snapshot",
                    "name": label,
                    "trigger_word": trigger,
                    "image_count": len(items) if items else int(snap.get("image_count") or 0),
                    "thumbnails": thumbs,
                }
            )
        except Exception as exc:
            logger.warning("Skipping broken snapshot entry in Experimental options: %s", exc)

    checkpoints_out: list[dict[str, Any]] = []
    ckpt_dir = paths["checkpoints"]
    if ckpt_dir.is_dir():
        for p in sorted(ckpt_dir.rglob("*.safetensors")):
            try:
                if not p.is_file():
                    continue
                rel = str(p.relative_to(ckpt_dir))
                fam = detect_checkpoint_family(p)
                checkpoints_out.append(
                    {
                        "name": rel,
                        "filename": p.name,
                        "path": str(p),
                        "model_family": fam,
                        "supported": fam in SUPPORTED_EXPERIMENTAL_FAMILIES,
                    }
                )
            except Exception as exc:
                logger.warning("Skipping unreadable checkpoint %s: %s", p, exc)

    seen_paths: set[str] = set()
    loras_out: list[dict[str, Any]] = _list_trained_project_loras(seen_paths)

    try:
        pref_targets = preference_store.list_lora_targets()
    except Exception as exc:
        logger.warning("Failed listing preference LoRA targets: %s", exc)
        pref_targets = []

    for t in pref_targets:
        try:
            raw_path = str(t.get("file_path") or t.get("path") or "").strip()
            if not raw_path:
                continue
            lp = Path(raw_path)
            if not lp.is_file():
                continue
            rp = str(lp.resolve())
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            fam = str(detect_model_family(path=lp, filename=lp.name).get("family") or "sdxl").lower()
            loras_out.append(
                {
                    "name": str(t.get("label") or t.get("name") or lp.stem),
                    "filename": lp.name,
                    "path": rp,
                    "model_family": fam,
                    "source": str(t.get("source") or "loras"),
                    "is_best_match": False,
                }
            )
        except Exception as exc:
            logger.warning("Skipping broken LoRA target %s: %s", t, exc)

    lora_dir = paths["loras"]
    if lora_dir.is_dir():
        for p in sorted(lora_dir.rglob("*.safetensors")):
            try:
                if not p.is_file():
                    continue
                rp = str(p.resolve())
                if rp in seen_paths:
                    continue
                seen_paths.add(rp)
                fam = str(detect_model_family(path=p, filename=p.name).get("family") or "sdxl").lower()
                loras_out.append(
                    {
                        "name": p.stem,
                        "filename": p.name,
                        "path": rp,
                        "model_family": fam,
                        "source": "loras",
                        "is_best_match": False,
                    }
                )
            except Exception as exc:
                logger.warning("Skipping unreadable LoRA %s: %s", p, exc)

    try:
        gpu_info = detect_gpu()
    except Exception as exc:
        logger.warning("GPU detection failed in Experimental options: %s", exc)
        gpu_info = {"name": "Unknown", "vram_gb": 0.0}
    vram_gb = float(gpu_info.get("vram_gb") or 0.0)
    defaults = get_vram_tier_defaults(vram_gb)

    try:
        pref_summary = preference_store.get_summary()
    except Exception as exc:
        logger.warning("Preference summary failed in Experimental options: %s", exc)
        pref_summary = {}
    liked = int(pref_summary.get("liked_count") or 0)
    disliked = int(pref_summary.get("disliked_count") or 0)
    total_ratings = liked + disliked

    gpu_deps = check_experimental_gpu_deps()

    return {
        "ok": True,
        "datasets": {
            "projects": projects_out,
            "snapshots": snapshots_out,
        },
        "checkpoints": checkpoints_out,
        "loras": loras_out,
        "gpu": gpu_info,
        "gpu_deps": gpu_deps,
        "defaults": defaults,
        "ratings": {
            "total": total_ratings,
            "liked": liked,
            "disliked": disliked,
            "paired_count": int(pref_summary.get("paired_count") or 0),
        },
        "gpu_coordinator": gpu_coordinator.get_status(),
    }


# ---------------------------------------------------------------------------
# Shared Loop Core (invoked by experimental_worker.py in GPU subprocess, or
# in-process by CPU unit tests with an injected FakeExperimentalAdapter)
# ---------------------------------------------------------------------------


def _run_probes_with_adapter(
    *,
    adapter: ExperimentalWorkerAdapter,
    run_dir: Path,
    round_idx: int,
    ckpt_path: Path,
    lora_path: Optional[Path],
    probe_specs: Sequence[dict[str, Any]],
    real_centroid: np.ndarray,
    offload_unet: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    probe_dir = run_dir / f"round_{round_idx:02d}" / "probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    out_by_w: dict[float, dict[str, Any]] = {}
    for weight in (1.0, 0.7):
        items: list[dict[str, Any]] = []
        for idx, pspec in enumerate(probe_specs):
            img = adapter.generate_image(
                checkpoint_path=ckpt_path,
                lora_path=lora_path,
                lora_weight=weight,
                spec=pspec,
                offload_unet=offload_unet,
            )
            img.save(probe_dir / f"probe_w{int(weight * 10)}_{idx:02d}.png", format="PNG")
            feat = adapter.analyze_image(img)
            items.append(feat)
        out_by_w[weight] = evaluate_probe_metrics(items, real_centroid)
    return out_by_w[1.0], out_by_w[0.7]


def run_experimental_loop_core(
    *,
    run_id: str,
    run_dir: Path,
    cfg: dict[str, Any],
    real_items: Sequence[dict[str, Any]],
    rated_pairs: Sequence[dict[str, Any]],
    adapter: ExperimentalWorkerAdapter,
    stop_event: threading.Event,
    emit_event: Callable[[dict[str, Any]], None],
) -> None:
    """Execute the full Experimental Training loop and emit structured events."""
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(cfg["checkpoint_path"])
    family = str(cfg["model_family"])
    trigger = str(cfg["trigger_word"])
    offload_unet = bool(cfg["offload_unet"])
    total_rounds = int(cfg["rounds"])
    lora_base_name = str(cfg["lora_base_name"])

    real_imgs = [Path(it["path"]) for it in real_items]
    real_captions = [str(it.get("caption") or "") for it in real_items]
    dataset_manifest_hash = str(cfg.get("dataset_manifest_hash") or compute_dataset_manifest_hash(real_items))

    def emit_progress(
        *,
        round_idx: int,
        phase: str,
        phase_label: str,
        progress: float,
        progress_text: str,
        eta_sec: Optional[int] = None,
    ) -> None:
        emit_event(
            {
                "event": "progress",
                "current_round": int(round_idx),
                "phase": phase,
                "phase_label": phase_label,
                "progress": round(float(max(0.0, min(1.0, progress))), 4),
                "progress_text": progress_text,
                "eta_sec": eta_sec,
            }
        )

    adapter.ensure_ready()

    emit_progress(
        round_idx=0,
        phase="initializing",
        phase_label="Checking images",
        progress=0.05,
        progress_text=f"Analyzing {len(real_imgs)} real dataset photos…",
    )
    real_sface: list[np.ndarray] = []
    real_mixed: list[np.ndarray] = []
    real_clip: list[np.ndarray] = []
    real_sharp: list[float] = []
    real_sat: list[float] = []
    for p in real_imgs:
        with Image.open(p) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        feat = adapter.analyze_image(rgb)
        real_sharp.append(float(feat["sharpness"]))
        real_sat.append(float(feat["saturation"]))
        if feat.get("clip_emb") is not None:
            real_clip.append(_l2_normalize(feat["clip_emb"]))
        if feat.get("sface_emb") is not None and len(feat.get("face_boxes") or []) > 0:
            sf = _l2_normalize(feat["sface_emb"])
            real_sface.append(sf)
            real_mixed.append(
                build_mixed_embedding(feat["clip_emb"], sf, feat["latent_16x16"])
            )
    if not real_sface:
        raise RuntimeError(
            "YuNet/SFace could not detect a usable face in the real dataset photos."
        )

    real_centroid = _l2_normalize(np.mean(np.stack(real_sface, axis=0), axis=0))
    real_cosines = [cosine_similarity(sf, real_centroid) for sf in real_sface]
    real_image_stats = {
        "mean_sharpness": float(np.mean(real_sharp)) if real_sharp else 0.0,
        "mean_saturation": float(np.mean(real_sat)) if real_sat else 0.0,
    }
    buffer_embs: list[np.ndarray] = list(real_mixed)
    spread_round0 = compute_embedding_spread(real_clip) or 0.5

    current_lora_path: Optional[Path] = (
        Path(cfg["starting_lora"]) if cfg.get("starting_lora") else None
    )
    r0_dir = rdir / "round_00"
    r0_dir.mkdir(parents=True, exist_ok=True)
    r0_lora = r0_dir / f"{lora_base_name}_r00.safetensors"
    if cfg["start_mode"] == "scratch":
        emit_progress(
            round_idx=0,
            phase="training",
            phase_label="Training",
            progress=0.1,
            progress_text="Round 0 · Training initial LoRA from scratch (TE enabled)…",
        )
        r0_mhash = hashlib.sha256(f"{run_id}|r0|{dataset_manifest_hash}".encode("utf-8")).hexdigest()[:16]
        adapter.train_round(
            run_id=run_id,
            round_idx=0,
            checkpoint_path=ckpt_path,
            starting_lora_path=None,
            start_mode="scratch",
            real_images=real_imgs,
            synthetic_items=[],
            out_lora_path=r0_lora,
            out_resume_path=r0_dir / "resume_state.pt",
            manifest_hash=r0_mhash,
            rated_pairs=[],
            offload_unet=offload_unet,
            real_captions=real_captions,
            trigger_word=trigger,
            dataset_manifest_hash=dataset_manifest_hash,
            on_step=lambda cur, tot: emit_progress(
                round_idx=0,
                phase="training",
                phase_label="Training",
                progress=0.10 + 0.04 * (cur / max(1, tot)),
                progress_text=f"Round 0 · Step {cur} of {tot}",
            ),
            stop_event=stop_event,
        )
        current_lora_path = r0_lora
        if stop_event.is_set():
            emit_event(
                {
                    "event": "finished",
                    "status": "stopped",
                    "banner": "Stopped during Round 0.",
                }
            )
            return
    elif current_lora_path and current_lora_path.is_file():
        shutil.copy2(current_lora_path, r0_lora)
        current_lora_path = r0_lora

    probe_specs = build_probe_specs(family, trigger)
    emit_progress(
        round_idx=0,
        phase="checking",
        phase_label="Checking images",
        progress=0.15,
        progress_text="Running baseline held-out probes…",
    )
    r0_w10, r0_w07 = _run_probes_with_adapter(
        adapter=adapter,
        run_dir=rdir,
        round_idx=0,
        ckpt_path=ckpt_path,
        lora_path=current_lora_path,
        probe_specs=probe_specs,
        real_centroid=real_centroid,
        offload_unet=offload_unet,
    )
    round0_metrics = r0_w10
    prev_metrics = r0_w10
    spread_round0 = max(1e-6, float(r0_w10.get("diversity") or spread_round0))

    r0_manifest = {
        "run_id": run_id,
        "round": 0,
        "dataset_manifest_hash": dataset_manifest_hash,
        "lora_path": str(current_lora_path) if current_lora_path else "",
        "probes_w10": r0_w10,
        "probes_w07": r0_w07,
        "rolled_back": False,
        "created_at": _utc_now_iso(),
    }
    (r0_dir / "manifest.json").write_text(json.dumps(r0_manifest, indent=2), encoding="utf-8")

    emit_event(
        {
            "event": "snapshot",
            "round": 0,
            "identity_mean": r0_w10["identity_mean"],
            "diversity": r0_w10["diversity"],
            "rolled_back": False,
            "snapshot": {
                "round": 0,
                "identity_mean": r0_w10["identity_mean"],
                "identity_pass_rate": r0_w10["identity_pass_rate"],
                "diversity": r0_w10["diversity"],
                "probes_w07": r0_w07,
                "kept": 0,
                "rejected": 0,
                "rolled_back": False,
                "rollback_reasons": [],
                "is_current": True,
                "is_best": True,
                "inactive": False,
                "lora_path": str(current_lora_path) if current_lora_path else "",
            },
        }
    )

    history_rounds: list[dict[str, Any]] = []
    accepted_synthetic_pool: list[dict[str, Any]] = []
    active_round = 0
    zero_accepted_streak = 0
    last_gate_summary = ""

    for r_idx in range(1, total_rounds + 1):
        if stop_event.is_set():
            break

        round_dir = rdir / f"round_{r_idx:02d}"
        cand_dir = round_dir / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)

        specs = sample_round_prompts(
            run_id=run_id,
            round_idx=r_idx,
            count=int(cfg["candidates_per_round"]),
            trigger=trigger,
            family=family,
            base_resolution=str(cfg["resolution"]),
        )
        raw_candidates: list[dict[str, Any]] = []
        cand_ui_records: list[dict[str, Any]] = []
        for idx, spec in enumerate(specs):
            if stop_event.is_set():
                break
            emit_progress(
                round_idx=r_idx,
                phase="generating",
                phase_label="Making images",
                progress=(idx / max(1, len(specs))) * 0.45,
                progress_text=f"Making images · {idx + 1} of {len(specs)}",
            )
            img = adapter.generate_image(
                checkpoint_path=ckpt_path,
                lora_path=current_lora_path,
                lora_weight=float(spec["lora_weight"]),
                spec=spec,
                offload_unet=offload_unet,
            )
            fname = f"r{r_idx:02d}_c{idx:03d}.png"
            fpath = cand_dir / fname
            img.save(fpath, format="PNG")
            feat = adapter.analyze_image(img)
            feat["id"] = fname
            feat["file"] = fname
            feat["path"] = str(fpath)
            feat["url"] = f"/api/experimental/candidate/{run_id}/{fname}"
            feat["prompt"] = spec["prompt"]
            feat["seed"] = spec["seed"]
            feat["lora_weight"] = spec["lora_weight"]
            feat["user_rating"] = None
            raw_candidates.append(feat)

        if stop_event.is_set() and not raw_candidates:
            break

        emit_progress(
            round_idx=r_idx,
            phase="checking",
            phase_label="Checking images",
            progress=0.50,
            progress_text=f"Checking images · {len(raw_candidates)} candidates",
        )
        spread_now = float(prev_metrics.get("diversity") or spread_round0)
        gate_out = evaluate_candidates_gates(
            raw_candidates,
            real_centroid=real_centroid,
            real_cosines=real_cosines,
            buffer_embeddings=buffer_embs,
            pref_strength=str(cfg["pref_strength"]),
            pref_source=str(cfg["pref_source"]),
            spread_now=spread_now,
            spread_round0=spread_round0,
            accept_max=int(cfg["accept_max"]),
        )

        by_id = {c["id"]: c for c in raw_candidates}
        accepted_this_round: list[dict[str, Any]] = []
        for res in gate_out["results"]:
            c = by_id[res["id"]]
            ui_rec = {
                "id": res["id"],
                "round": r_idx,
                "file": c["file"],
                "url": c["url"],
                "accepted": bool(res["accepted"]),
                "reason": res["reason"],
                "reason_label": res["reason_label"],
                "identity_cosine": res["identity_cosine"],
                "surprise": res["surprise"],
                "final_score": res["final_score"],
                "loss_weight": res["loss_weight"],
            }
            cand_ui_records.append(ui_rec)
            if res["accepted"]:
                accepted_this_round.append(
                    {
                        "path": c["path"],
                        "prompt": c["prompt"],
                        "loss_weight": res["loss_weight"],
                        "identity_cosine": res["identity_cosine"],
                        "_mixed": build_mixed_embedding(c["clip_emb"], c["sface_emb"], c["latent_16x16"]),
                    }
                )

        emit_event({"event": "candidates", "candidates": cand_ui_records})

        gate_summary = format_gate_summary(gate_out)
        passed_count = int(gate_out["passed_gates_count"])
        accepted_count = int(gate_out["accepted_count"])
        real_only_round = passed_count < EARLY_STOP_MIN_PASSED
        zero_accepted_streak = zero_accepted_streak + 1 if accepted_count == 0 else 0
        emit_progress(
            round_idx=r_idx,
            phase="checking",
            phase_label="Checking images",
            progress=0.55,
            progress_text=f"Round {r_idx} checks · {gate_summary}",
        )
        logger.info("Round %s gate results: %s", r_idx, gate_summary)

        if zero_accepted_streak >= 2:
            manifest = {
                "run_id": run_id,
                "round": r_idx,
                "gate_stats": gate_out,
                "gate_summary": gate_summary,
                "candidates": cand_ui_records,
                "real_only": True,
                "stopped_reason": "two_consecutive_rounds_zero_accepted",
                "created_at": _utc_now_iso(),
            }
            (round_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
            emit_event(
                {
                    "event": "finished",
                    "status": "completed",
                    "banner": (
                        f"Finished after Round {r_idx}: two rounds in a row accepted 0 candidates. "
                        f"Round {r_idx}: {gate_summary}. Pick a saved round to use."
                    ),
                }
            )
            return

        if stop_event.is_set():
            break

        if real_only_round:
            logger.info(
                "Round %s: %s candidates passed the gates (minimum %s); training on real photos only.",
                r_idx,
                passed_count,
                EARLY_STOP_MIN_PASSED,
            )
            accepted_this_round = []
        else:
            for item in accepted_this_round:
                buffer_embs.append(item["_mixed"])
        for item in accepted_this_round:
            item.pop("_mixed", None)

        if real_only_round:
            active_synthetic = []
        else:
            accepted_synthetic_pool.extend(accepted_this_round)
            max_syn = max_synthetic_count_for_mix(len(real_imgs), int(cfg["synthetic_cap_pct"]))
            active_synthetic = accepted_synthetic_pool[-max_syn:] if max_syn > 0 else []
        last_gate_summary = gate_summary

        train_note = (
            f" · fewer than {EARLY_STOP_MIN_PASSED} candidates passed, training on real photos only"
            if real_only_round
            else ""
        )
        emit_progress(
            round_idx=r_idx,
            phase="training",
            phase_label="Training",
            progress=0.60,
            progress_text=f"Training · Round {r_idx} of {total_rounds}{train_note} · {gate_summary}",
        )
        manifest_hash = hashlib.sha256(
            json.dumps(
                {
                    "round": r_idx,
                    "dataset_manifest_hash": dataset_manifest_hash,
                    "accepted": [x["path"] for x in active_synthetic],
                    "cap": cfg["synthetic_cap_pct"],
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:16]
        out_lora = round_dir / f"{lora_base_name}_r{r_idx:02d}.safetensors"
        out_resume = round_dir / "resume_state.pt"
        train_meta = adapter.train_round(
            run_id=run_id,
            round_idx=r_idx,
            checkpoint_path=ckpt_path,
            starting_lora_path=current_lora_path,
            start_mode=str(cfg["start_mode"]),
            real_images=real_imgs,
            synthetic_items=active_synthetic,
            out_lora_path=out_lora,
            out_resume_path=out_resume,
            manifest_hash=manifest_hash,
            rated_pairs=rated_pairs,
            offload_unet=offload_unet,
            real_captions=real_captions,
            trigger_word=trigger,
            dataset_manifest_hash=dataset_manifest_hash,
            on_step=lambda cur, tot: emit_progress(
                round_idx=r_idx,
                phase="training",
                phase_label="Training",
                progress=0.60 + 0.25 * (cur / max(1, tot)),
                progress_text=f"Training · Step {cur} of {tot}",
            ),
            stop_event=stop_event,
        )
        if stop_event.is_set():
            break

        emit_progress(
            round_idx=r_idx,
            phase="saving",
            phase_label="Saving round",
            progress=0.90,
            progress_text="Saving round · evaluating held-out probes",
        )
        curr_w10, curr_w07 = _run_probes_with_adapter(
            adapter=adapter,
            run_dir=rdir,
            round_idx=r_idx,
            ckpt_path=ckpt_path,
            lora_path=out_lora,
            probe_specs=probe_specs,
            real_centroid=real_centroid,
            offload_unet=offload_unet,
        )
        should_rb, rb_reasons = check_rollback(
            prev_metrics=prev_metrics,
            curr_metrics=curr_w10,
            round0_metrics=round0_metrics,
            real_image_stats=real_image_stats,
        )

        id_gain = float(curr_w10["identity_mean"]) - float(prev_metrics["identity_mean"])
        prev_div = max(1e-6, float(prev_metrics["diversity"]))
        div_gain_pct = (float(curr_w10["diversity"]) - float(prev_metrics["diversity"])) / prev_div

        round_record = {
            "round": r_idx,
            "rolled_back": should_rb,
            "rollback_reasons": rb_reasons,
            "identity_gain": round(id_gain, 5),
            "diversity_gain_pct": round(div_gain_pct, 5),
        }
        history_rounds.append(round_record)

        if not should_rb:
            current_lora_path = out_lora
            prev_metrics = curr_w10
            active_round = r_idx

        manifest = {
            "run_id": run_id,
            "round": r_idx,
            "dataset_manifest_hash": dataset_manifest_hash,
            "manifest_hash": manifest_hash,
            "train_meta": train_meta,
            "gate_stats": {
                "passed_gates_count": gate_out["passed_gates_count"],
                "accepted_count": gate_out["accepted_count"],
                "rejected_count": gate_out["rejected_count"],
                "reason_counts": gate_out["reason_counts"],
                "rel_threshold": gate_out["rel_threshold"],
                "surprise_p35": gate_out["surprise_p35"],
                "surprise_p90": gate_out["surprise_p90"],
            },
            "candidates": cand_ui_records,
            "gate_summary": gate_summary,
            "real_only": bool(real_only_round),
            "synthetic_used": len(active_synthetic),
            "probes_w10": curr_w10,
            "probes_w07": curr_w07,
            "rolled_back": should_rb,
            "rollback_reasons": rb_reasons,
            "lora_path": str(out_lora),
            "created_at": _utc_now_iso(),
        }
        (round_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

        emit_event(
            {
                "event": "snapshot",
                "round": r_idx,
                "identity_mean": curr_w10["identity_mean"],
                "diversity": curr_w10["diversity"],
                "rolled_back": should_rb,
                "snapshot": {
                    "round": r_idx,
                    "identity_mean": curr_w10["identity_mean"],
                    "identity_pass_rate": curr_w10["identity_pass_rate"],
                    "diversity": curr_w10["diversity"],
                    "probes_w07": curr_w07,
                    "kept": 0 if real_only_round else gate_out["accepted_count"],
                    "rejected": gate_out["rejected_count"],
                    "gate_summary": gate_summary,
                    "real_only": bool(real_only_round),
                    "rolled_back": should_rb,
                    "rollback_reasons": rb_reasons,
                    "is_current": not should_rb,
                    "is_best": False,
                    "inactive": False,
                    "lora_path": str(out_lora),
                },
            }
        )

        stop_early, stop_reason = check_early_stop(
            history_rounds, gate_out["passed_gates_count"]
        )
        # Too few passing candidates no longer ends the run; that round trains on real photos only.
        if stop_early and stop_reason == "fewer_than_4_candidates":
            stop_early = False
        if stop_early:
            emit_event(
                {
                    "event": "finished",
                    "status": "completed",
                    "banner": (
                        f"Stopped early after Round {r_idx} ({stop_reason.replace('_', ' ')}). "
                        f"Round {r_idx}: {gate_summary}. Pick a round to use."
                    ),
                }
            )
            return

    if stop_event.is_set():
        emit_event(
            {
                "event": "finished",
                "status": "stopped",
                "banner": (
                    f"Stopped after Round {active_round}."
                    + (f" Last round: {last_gate_summary}." if last_gate_summary else "")
                ),
            }
        )
    else:
        emit_event(
            {
                "event": "finished",
                "status": "completed",
                "banner": (
                    f"Finished {total_rounds} rounds."
                    + (f" Last round: {last_gate_summary}." if last_gate_summary else "")
                    + " Pick a round to use."
                ),
            }
        )


# ---------------------------------------------------------------------------
# Experimental Loop Manager (Orchestrator + GPU Subprocess + Persistence)
# ---------------------------------------------------------------------------


class ExperimentalLoopManager:
    """Manages Experimental Training runs, GPU subprocess, rollback, and export."""

    def __init__(self, adapter: Optional[ExperimentalWorkerAdapter] = None) -> None:
        self._lock = threading.RLock()
        self._adapter: Optional[ExperimentalWorkerAdapter] = adapter
        self._worker_python_override: Optional[str] = None
        self._worker_script_override: Optional[Path] = None
        self._stop_event = threading.Event()
        self._stop_flag: Optional[Path] = None
        self._proc: Optional[subprocess.Popen[str]] = None
        self._thread: Optional[threading.Thread] = None
        self._state: Optional[dict[str, Any]] = None

    def set_adapter(self, adapter: Optional[ExperimentalWorkerAdapter]) -> None:
        with self._lock:
            self._adapter = adapter

    def set_worker_override(
        self,
        *,
        python_bin: Optional[str] = None,
        worker_script: Optional[Path] = None,
    ) -> None:
        with self._lock:
            self._worker_python_override = python_bin
            self._worker_script_override = worker_script

    def reset_for_tests(self) -> None:
        with self._lock:
            self._stop_event.set()
            proc = self._proc
            stop_flag = self._stop_flag
            self._proc = None
            self._stop_flag = None
            self._thread = None
            self._state = None
            self._adapter = None
            self._worker_python_override = None
            self._worker_script_override = None
            self._stop_event.clear()
        if proc is not None and proc.poll() is None:
            self._kill_process_group(proc, signal.SIGKILL)
        if stop_flag is not None:
            try:
                stop_flag.unlink(missing_ok=True)
            except OSError:
                pass

    def _exp_root(self) -> Path:
        root = get_paths()["experimental"]
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _latest_pointer(self) -> Path:
        return self._exp_root() / "latest_run.json"

    def _run_dir(self, run_id: str) -> Path:
        if not _RUN_ID_RE.match(run_id or ""):
            raise ValueError("Invalid experimental run id.")
        root = self._exp_root().resolve()
        rdir = (root / run_id).resolve()
        try:
            rdir.relative_to(root)
        except Exception as exc:
            raise ValueError("Invalid experimental run path.") from exc
        return rdir

    def _save_state_locked(self) -> None:
        if not self._state:
            return
        run_id = str(self._state.get("run_id") or "")
        if not run_id:
            return
        rdir = self._run_dir(run_id)
        rdir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._state, indent=2)
        (rdir / "run_state.json").write_text(payload, encoding="utf-8")
        self._latest_pointer().write_text(
            json.dumps({"run_id": run_id, "updated_at": _utc_now_iso()}, indent=2),
            encoding="utf-8",
        )

    def _load_latest_state_locked(self) -> Optional[dict[str, Any]]:
        ptr = self._latest_pointer()
        if not ptr.is_file():
            return None
        try:
            info = json.loads(ptr.read_text(encoding="utf-8"))
            rid = str(info.get("run_id") or "")
            if not rid or not _RUN_ID_RE.match(rid):
                return None
            sp = self._run_dir(rid) / "run_state.json"
            if not sp.is_file():
                return None
            data = json.loads(sp.read_text(encoding="utf-8"))
            if data.get("status") in ("running", "stopping") and not (
                (self._thread and self._thread.is_alive())
                or (self._proc and self._proc.poll() is None)
            ):
                data["status"] = "stopped"
                data["banner"] = "Previous run was interrupted by a restart. Completed rounds are preserved."
            return data
        except Exception:
            return None

    def is_active(self) -> bool:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            if self._thread is not None and self._thread.is_alive():
                return True
            return bool(self._state and self._state.get("status") in ("running", "stopping"))

    def get_status(self, run_id: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            if run_id:
                sp = self._run_dir(run_id) / "run_state.json"
                if sp.is_file():
                    data = json.loads(sp.read_text(encoding="utf-8"))
                    data["ok"] = True
                    data["gpu"] = gpu_coordinator.get_status()
                    return data
            if self._state is None:
                self._state = self._load_latest_state_locked()
            if self._state is None:
                return {
                    "ok": True,
                    "status": "idle",
                    "run_id": None,
                    "current_round": 0,
                    "total_rounds": DEFAULT_ROUNDS,
                    "active_round": 0,
                    "best_round": None,
                    "phase": "idle",
                    "phase_label": "",
                    "progress": 0.0,
                    "progress_text": "",
                    "eta_sec": None,
                    "banner": "",
                    "error": "",
                    "candidates": [],
                    "trends": {"rounds": [], "identity": [], "diversity": []},
                    "snapshots": [],
                    "gpu": gpu_coordinator.get_status(),
                }
            out = json.loads(json.dumps(self._state))
            out["ok"] = True
            out["gpu"] = gpu_coordinator.get_status()
            return out

    def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate configuration, acquire GPU lock, and launch the GPU worker subprocess."""
        with self._lock:
            if self.is_active():
                raise GpuBusyError(
                    "GPU busy: Experimental Training is already running. Wait for it to finish or stop it first.",
                    owner="experimental",
                    detail=str((self._state or {}).get("run_id") or ""),
                )

        ds_kind = str(payload.get("dataset_kind") or "project").strip().lower()
        ds_id = str(payload.get("dataset_id") or "").strip()
        ds_info = resolve_dataset_items(ds_kind, ds_id)
        real_items = ds_info["items"]
        trigger_default = str(ds_info["trigger_word"])
        ds_label = str(ds_info["label"])
        dataset_manifest_hash = str(ds_info["manifest_hash"])
        ds_err = validate_dataset_photo_count(len(real_items))
        if ds_err:
            raise ValueError(ds_err)

        paths = get_paths()
        ckpt_name = str(payload.get("checkpoint") or "").strip()
        if not ckpt_name:
            raise ValueError("Choose a base checkpoint.")
        ckpt_path = (paths["checkpoints"] / ckpt_name).resolve()
        if not ckpt_path.is_file():
            alt = Path(ckpt_name).resolve()
            if alt.is_file():
                ckpt_path = alt
            else:
                raise ValueError(f"Base checkpoint '{ckpt_name}' not found.")
        family = detect_checkpoint_family(
            ckpt_path,
            explicit_override=str(payload.get("model_family_override") or ""),
        )
        if family not in SUPPORTED_EXPERIMENTAL_FAMILIES:
            raise ValueError("This checkpoint isn't supported for training yet.")

        start_mode = str(payload.get("start_mode") or "continue").strip().lower()
        if start_mode not in ("continue", "scratch"):
            raise ValueError("start_mode must be 'continue' or 'scratch'.")

        starting_lora_path: Optional[Path] = None
        lora_base_name = _safe_stem(str(payload.get("new_lora_name") or "subject_experimental"))
        if start_mode == "continue":
            lora_raw = str(payload.get("starting_lora") or "").strip()
            if not lora_raw:
                raise ValueError("Choose the LoRA to continue, or switch to Start from scratch.")
            cand_p = Path(lora_raw)
            if not cand_p.is_file():
                cand_p = paths["loras"] / lora_raw
            if not cand_p.is_file():
                raise ValueError(f"Starting LoRA '{lora_raw}' not found.")
            starting_lora_path = cand_p.resolve()
            lora_base_name = _safe_stem(starting_lora_path.stem)

        # In production subprocess mode, fail fast if GPU Python is missing required deps.
        if self._adapter is None and self._worker_script_override is None:
            dep_info = check_experimental_gpu_deps(python_bin=self._worker_python_override)
            if not dep_info.get("ok"):
                missing = ", ".join(dep_info.get("missing") or [])
                raise AuxModelUnavailableError(
                    f"Missing GPU runtime dependencies ({missing}) in {dep_info.get('python')}. "
                    "Restart the pod so startup installs them."
                )

        gpu_info = detect_gpu()
        tier_defaults = get_vram_tier_defaults(float(gpu_info.get("vram_gb") or 0.0))
        rounds = max(1, min(MAX_ROUNDS, int(payload.get("rounds") or tier_defaults["rounds"])))
        candidates_per_round = max(
            4, min(64, int(payload.get("candidates_per_round") or tier_defaults["candidates_per_round"]))
        )
        accept_max = max(1, min(24, int(payload.get("accept_max") or DEFAULT_ACCEPT_MAX)))
        resolution = str(payload.get("resolution") or DEFAULT_RESOLUTION).strip()
        synthetic_cap_pct = clamp_synthetic_cap(
            payload.get("synthetic_cap_pct", DEFAULT_SYNTHETIC_CAP_PCT)
        )
        pref_source = str(payload.get("pref_source") or "auto").strip().lower()
        if pref_source not in ("auto", "ratings"):
            pref_source = "auto"
        pref_strength = str(payload.get("pref_strength") or "medium").strip().lower()
        if pref_strength not in PREF_STRENGTH_WEIGHTS:
            pref_strength = "medium"

        if pref_source == "ratings":
            pref_summary = preference_store.get_summary()
            liked = int(pref_summary.get("liked_count") or 0)
            disliked = int(pref_summary.get("disliked_count") or 0)
            if liked < 5 or disliked < 5:
                raise ValueError(
                    f"You have {liked} 👍 and {disliked} 👎. Rate more images in Generate, or use Auto."
                )

        run_id = f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        gpu_coordinator.acquire_for_heavy_task("experimental", detail=run_id)

        trigger = str(payload.get("trigger_word") or trigger_default).strip() or "ohwx"
        cfg = {
            "dataset_kind": ds_kind,
            "dataset_id": ds_id,
            "dataset_label": ds_label,
            "dataset_count": len(real_items),
            "dataset_manifest_hash": dataset_manifest_hash,
            "trigger_word": trigger,
            "checkpoint": ckpt_name,
            "checkpoint_path": str(ckpt_path),
            "model_family": family,
            "start_mode": start_mode,
            "starting_lora": str(starting_lora_path) if starting_lora_path else "",
            "lora_base_name": lora_base_name,
            "rounds": rounds,
            "candidates_per_round": candidates_per_round,
            "accept_max": accept_max,
            "resolution": resolution,
            "synthetic_cap_pct": synthetic_cap_pct,
            "pref_source": pref_source,
            "pref_strength": pref_strength,
            "offload_unet": bool(tier_defaults["offload_unet"]),
        }

        rated_pairs = list(preference_store.build_dpo_pairs())

        with self._lock:
            self._stop_event.clear()
            self._state = {
                "run_id": run_id,
                "status": "running",
                "started_at": _utc_now_iso(),
                "finished_at": None,
                "config": cfg,
                "current_round": 0,
                "total_rounds": rounds,
                "active_round": 0,
                "best_round": None,
                "phase": "initializing",
                "phase_label": "Checking images",
                "progress": 0.0,
                "progress_text": "Starting Experimental Training…",
                "eta_sec": None,
                "banner": "",
                "error": "",
                "candidates": [],
                "trends": {"rounds": [], "identity": [], "diversity": []},
                "snapshots": [],
            }
            self._save_state_locked()

            if self._adapter is not None:
                t = threading.Thread(
                    target=self._run_inprocess,
                    args=(run_id, cfg, real_items, rated_pairs),
                    daemon=True,
                )
                self._thread = t
                t.start()
            else:
                try:
                    self._launch_worker_subprocess_locked(run_id, cfg, real_items, rated_pairs)
                except Exception as exc:
                    self._state["status"] = "error"
                    self._state["finished_at"] = _utc_now_iso()
                    self._state["error"] = str(exc)
                    self._state["banner"] = str(exc)
                    self._save_state_locked()
                    gpu_coordinator.release_heavy_task("experimental")
                    raise

        return self.get_status()

    def _launch_worker_subprocess_locked(
        self,
        run_id: str,
        cfg: dict[str, Any],
        real_items: Sequence[dict[str, Any]],
        rated_pairs: Sequence[dict[str, Any]],
    ) -> None:
        rdir = self._run_dir(run_id)
        rdir.mkdir(parents=True, exist_ok=True)
        stop_flag = Path(tempfile.gettempdir()) / f"plinth_exp_stop_{run_id}_{os.getpid()}.flag"
        try:
            stop_flag.unlink(missing_ok=True)
        except OSError:
            pass
        self._stop_flag = stop_flag

        worker_cfg_path = rdir / "worker_config.json"
        worker_payload = {
            "run_id": run_id,
            "run_dir": str(rdir),
            "cfg": cfg,
            "real_items": [
                {"path": str(it["path"]), "caption": str(it.get("caption") or "")}
                for it in real_items
            ],
            "rated_pairs": rated_pairs,
            "aux_dir": str(get_paths()["aux_models"]),
            "stop_flag": str(stop_flag),
        }
        worker_cfg_path.write_text(json.dumps(worker_payload, indent=2), encoding="utf-8")

        py_bin = self._worker_python_override or find_native_python()
        worker_script = (
            self._worker_script_override
            or (Path(__file__).resolve().parent / "experimental_worker.py")
        )
        cmd = [py_bin, "-u", str(worker_script), "--config", str(worker_cfg_path)]
        env = _build_worker_env(include_hf_token=True)

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        self._proc = proc
        t = threading.Thread(
            target=self._monitor_worker_process,
            args=(run_id, proc, stop_flag),
            daemon=True,
        )
        self._thread = t
        t.start()

    def _handle_worker_event(self, ev: dict[str, Any]) -> None:
        etype = str(ev.get("event") or "")
        with self._lock:
            if not self._state:
                return
            if etype == "progress":
                self._state["current_round"] = int(ev.get("current_round") or 0)
                self._state["phase"] = str(ev.get("phase") or "")
                self._state["phase_label"] = str(ev.get("phase_label") or "")
                self._state["progress"] = round(float(max(0.0, min(1.0, float(ev.get("progress") or 0.0)))), 4)
                self._state["progress_text"] = str(ev.get("progress_text") or "")
                self._state["eta_sec"] = ev.get("eta_sec")
                self._save_state_locked()
            elif etype == "candidates":
                cands = ev.get("candidates") or []
                if isinstance(cands, list):
                    self._state["candidates"].extend(cands)
                    self._save_state_locked()
            elif etype == "snapshot":
                r_idx = int(ev.get("round") or 0)
                snap_entry = ev.get("snapshot")
                should_rb = bool(ev.get("rolled_back"))
                self._state["trends"]["rounds"].append(r_idx)
                self._state["trends"]["identity"].append(ev.get("identity_mean"))
                self._state["trends"]["diversity"].append(ev.get("diversity"))
                if not should_rb:
                    for s in self._state["snapshots"]:
                        s["is_current"] = False
                    self._state["active_round"] = r_idx
                if isinstance(snap_entry, dict):
                    self._state["snapshots"].append(snap_entry)
                valid_snaps = [s for s in self._state["snapshots"] if not s.get("rolled_back")]
                if valid_snaps:
                    best = max(valid_snaps, key=lambda s: float(s.get("identity_mean") or 0.0))
                    for s in self._state["snapshots"]:
                        s["is_best"] = (s.get("round") == best.get("round"))
                    self._state["best_round"] = best.get("round")
                self._save_state_locked()
            elif etype == "finished":
                self._state["finished_at"] = _utc_now_iso()
                self._state["progress"] = 1.0
                self._state["status"] = str(ev.get("status") or "completed")
                self._state["banner"] = str(ev.get("banner") or "")
                self._save_state_locked()
            elif etype == "error":
                self._state["finished_at"] = _utc_now_iso()
                self._state["status"] = "error"
                msg = str(ev.get("error") or "Experimental Training worker failed.")
                self._state["error"] = msg
                self._state["banner"] = msg
                self._save_state_locked()

    def _monitor_worker_process(
        self,
        run_id: str,
        proc: subprocess.Popen[str],
        stop_flag: Path,
    ) -> None:
        tail_lines: list[str] = []
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if line.startswith("PLINTH_EVENT:"):
                        try:
                            ev = json.loads(line[len("PLINTH_EVENT:"):])
                            self._handle_worker_event(ev)
                        except Exception as exc:
                            logger.warning("Malformed experimental worker event: %s", exc)
                    elif line:
                        tail_lines.append(line)
                        if len(tail_lines) > 30:
                            tail_lines.pop(0)
            rc = proc.wait()
            with self._lock:
                if self._state and self._state.get("run_id") == run_id:
                    cur_status = self._state.get("status")
                    if cur_status in ("running", "stopping"):
                        self._state["finished_at"] = _utc_now_iso()
                        if self._stop_event.is_set() or cur_status == "stopping":
                            self._state["status"] = "stopped"
                            self._state["banner"] = (
                                f"Stopped after Round {self._state.get('active_round', 0)}."
                            )
                        elif rc != 0:
                            msg = tail_lines[-1] if tail_lines else f"Experimental worker exited with code {rc}."
                            self._state["status"] = "error"
                            self._state["error"] = msg
                            self._state["banner"] = msg
                        else:
                            self._state["status"] = "completed"
                            self._state["progress"] = 1.0
                        self._save_state_locked()
        except Exception as exc:
            with self._lock:
                if self._state and self._state.get("run_id") == run_id:
                    self._state["status"] = "error"
                    self._state["finished_at"] = _utc_now_iso()
                    self._state["error"] = str(exc)
                    self._state["banner"] = str(exc)
                    self._save_state_locked()
        finally:
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                if self._stop_flag is stop_flag:
                    self._stop_flag = None
            try:
                stop_flag.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                gpu_coordinator.release_heavy_task("experimental")
            except Exception:
                pass

    def _run_inprocess(
        self,
        run_id: str,
        cfg: dict[str, Any],
        real_items: Sequence[dict[str, Any]],
        rated_pairs: Sequence[dict[str, Any]],
    ) -> None:
        rdir = self._run_dir(run_id)
        adapter = self._adapter
        try:
            if adapter is None:
                raise RuntimeError("No adapter configured.")
            run_experimental_loop_core(
                run_id=run_id,
                run_dir=rdir,
                cfg=cfg,
                real_items=real_items,
                rated_pairs=rated_pairs,
                adapter=adapter,
                stop_event=self._stop_event,
                emit_event=self._handle_worker_event,
            )
        except Exception as exc:
            self._handle_worker_event({"event": "error", "error": str(exc)})
        finally:
            try:
                gpu_coordinator.release_heavy_task("experimental")
            except Exception:
                pass

    @staticmethod
    def _kill_process_group(proc: subprocess.Popen[str], sig: int) -> None:
        try:
            os.killpg(os.getpgid(proc.pid), sig)
        except Exception:
            try:
                proc.send_signal(sig)
            except Exception:
                pass

    def _escalate_stop(self, proc: subprocess.Popen[str]) -> None:
        try:
            proc.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            pass
        if proc.poll() is None:
            self._kill_process_group(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
                return
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            self._kill_process_group(proc, signal.SIGKILL)

    def stop(self) -> dict[str, Any]:
        proc_to_watch: Optional[subprocess.Popen[str]] = None
        with self._lock:
            self._stop_event.set()
            if self._stop_flag is not None:
                try:
                    self._stop_flag.write_text("stop\n", encoding="utf-8")
                except OSError:
                    pass
            if self._proc is not None and self._proc.poll() is None:
                proc_to_watch = self._proc
            if self._state and self._state.get("status") == "running":
                self._state["status"] = "stopping"
                self._state["progress_text"] = "Stopping after the current step…"
                self._save_state_locked()
        if proc_to_watch is not None:
            threading.Thread(
                target=self._escalate_stop,
                args=(proc_to_watch,),
                daemon=True,
            ).start()
        return self.get_status()

    def rollback(self, round_num: int) -> dict[str, Any]:
        """Set active LoRA to round_num and mark later rounds inactive (without deleting them)."""
        with self._lock:
            if self.is_active():
                raise ValueError("Stop the active run before rolling back.")
            if self._state is None:
                self._state = self._load_latest_state_locked()
            if not self._state:
                raise ValueError("No Experimental Training run to roll back.")
            snaps = self._state.get("snapshots") or []
            target = next((s for s in snaps if int(s.get("round", -1)) == int(round_num)), None)
            if not target:
                raise ValueError(f"Round {round_num} snapshot not found.")
            self._state["active_round"] = int(round_num)
            self._state["status"] = "rolled_back"
            self._state["banner"] = (
                f"Rolled back to Round {round_num}. Later rounds stay saved on disk."
            )
            for s in snaps:
                r = int(s.get("round", 0))
                s["is_current"] = (r == int(round_num))
                s["inactive"] = (r > int(round_num))
            self._save_state_locked()
        return self.get_status()

    def use_round(self, round_num: int, target_name: str = "") -> dict[str, Any]:
        """Copy the chosen round's LoRA into /workspace/models/loras/ as a new file."""
        with self._lock:
            if self.is_active():
                raise ValueError("Wait for the run to stop before saving a round.")
            if self._state is None:
                self._state = self._load_latest_state_locked()
            if not self._state:
                raise ValueError("No Experimental Training run available.")
            snaps = self._state.get("snapshots") or []
            target = next((s for s in snaps if int(s.get("round", -1)) == int(round_num)), None)
            if not target:
                raise ValueError(f"Round {round_num} snapshot not found.")
            src = Path(str(target.get("lora_path") or ""))
            if not src.is_file():
                raise ValueError(f"Round {round_num} LoRA file not found on disk.")
            base_name = str((self._state.get("config") or {}).get("lora_base_name") or "experimental")
            stem = _safe_stem(target_name or f"{base_name}_r{int(round_num)}")
            loras_dir = get_paths()["loras"]
            loras_dir.mkdir(parents=True, exist_ok=True)
            dst = loras_dir / f"{stem}.safetensors"
            counter = 2
            while dst.exists():
                dst = loras_dir / f"{stem}_{counter}.safetensors"
                counter += 1
            shutil.copy2(src, dst)
            return {
                "ok": True,
                "round": int(round_num),
                "filename": dst.name,
                "path": str(dst),
            }

    def resolve_candidate_file(self, run_id: str, filename: str) -> Path:
        rdir = self._run_dir(run_id)
        safe = Path(filename).name
        if not safe or safe != filename or "/" in filename or "\\" in filename or not safe.lower().endswith(".png"):
            raise ValueError("Invalid candidate filename.")
        for p in rdir.glob(f"round_*/candidates/{safe}"):
            rp = p.resolve()
            try:
                rp.relative_to(rdir.resolve())
            except Exception:
                continue
            if rp.is_file():
                return rp
        raise FileNotFoundError("Candidate image not found.")


experimental_loop_manager = ExperimentalLoopManager()
