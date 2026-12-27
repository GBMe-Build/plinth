"""Clean-room catalog of Plinth's 11 merge methods, 20 SDXL/Pony UNet blocks, and Easy semantic sliders.

Single source of truth for both the backend worker and the frontend plain-English method cards.
"""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------------
# 11 Merge Methods with Plain-English Explanations
# ---------------------------------------------------------------------------

MERGE_METHODS: list[dict[str, Any]] = [
    {
        "id": "weighted_sum",
        "name": "Weighted Sum",
        "tagline": "Smooth, predictable linear blend between Model A and Model B.",
        "plain_english": (
            "Blends every weight straight across: at Alpha 0.0 you get 100% Model A, "
            "at 0.5 you get an even 50/50 average, and at 1.0 you get 100% Model B. "
            "With extra donors, weights are normalized into a multi-way average."
        ),
        "when_to_use": (
            "Best starting point for almost every merge—especially when combining two "
            "checkpoints from the same family (like two Pony or two SDXL realism models)."
        ),
        "formula_hint": "(1 − α)·A + α·B",
        "requires_model_b": True,
        "requires_model_c": False,
        "supports_multi_donor": True,
        "params": [],
    },
    {
        "id": "slerp",
        "name": "SLERP",
        "tagline": "Curved spherical blend that preserves contrast and sharpness better than linear averaging.",
        "plain_english": (
            "Instead of cutting straight between two models (which can slightly shrink weight magnitudes "
            "and soften textures), SLERP rotates smoothly along the arc between Model A and Model B."
        ),
        "when_to_use": (
            "Great for 2-model blends when Weighted Sum looks slightly washed out or soft, "
            "especially for photorealistic skin texture and crisp lighting."
        ),
        "formula_hint": "sin((1−α)θ)/sin(θ)·A + sin(αθ)/sin(θ)·B",
        "requires_model_b": True,
        "requires_model_c": False,
        "supports_multi_donor": False,
        "params": [],
    },
    {
        "id": "add_difference",
        "name": "Add Difference",
        "tagline": "Transplant what makes Model B special (relative to base C) onto Model A.",
        "plain_english": (
            "Measures the difference (B − C) to isolate the style, realism, or training changes "
            "in Model B, then adds that delta onto Model A scaled by Alpha."
        ),
        "when_to_use": (
            "Ideal when you want to move a fine-tune's style or detail from one base onto a different "
            "checkpoint (e.g., A = your main Pony realism model, B = stylized Pony, C = base Pony)."
        ),
        "formula_hint": "A + α·(B − C)",
        "requires_model_b": True,
        "requires_model_c": True,
        "supports_multi_donor": False,
        "params": [],
    },
    {
        "id": "train_difference",
        "name": "Train Difference",
        "tagline": "Gentle, cosine-aware difference transplant that avoids over-cooking shared features.",
        "plain_english": (
            "Like Add Difference, it extracts (B − C) and applies it to Model A, but automatically "
            "scales the contribution down where Model A already moved in the same direction as B."
        ),
        "when_to_use": (
            "Use when standard Add Difference oversaturates, burns skin texture, or doubles up "
            "effects that Model A and Model B already share."
        ),
        "formula_hint": "A + α·scale(A,B,C)·(B − C)",
        "requires_model_b": True,
        "requires_model_c": True,
        "supports_multi_donor": False,
        "params": [],
    },
    {
        "id": "ties",
        "name": "TIES",
        "tagline": "Trim noise and resolve sign conflicts when combining multiple models.",
        "plain_english": (
            "Computes each donor's changes relative to Model A, drops the smallest noisy weights "
            "(controlled by Density), votes on the winning direction (+ or −) per parameter, "
            "and averages only the donors that agree."
        ),
        "when_to_use": (
            "Strong choice when merging 2–4 models that pull in different directions and "
            "Weighted Sum produces muddy details or anatomy conflicts."
        ),
        "formula_hint": "Trim(density) → Elect Sign → Disjoint Mean",
        "requires_model_b": True,
        "requires_model_c": False,
        "supports_multi_donor": True,
        "params": ["density"],
    },
    {
        "id": "dare",
        "name": "DARE",
        "tagline": "Randomly drops small redundant deltas and rescales the rest to reduce interference.",
        "plain_english": (
            "Drops a random fraction of each donor's delta weights (keeping Density fraction) "
            "and rescales the surviving weights by 1/Density so overall strength stays balanced "
            "while donors collide far less."
        ),
        "when_to_use": (
            "Useful when combining multiple specialized models (e.g., lighting + face + pose) "
            "and you want each donor's personality to stay distinct."
        ),
        "formula_hint": "A + α·Σ wᵢ·DropAndRescale(Mᵢ − A, p=density)",
        "requires_model_b": True,
        "requires_model_c": False,
        "supports_multi_donor": True,
        "params": ["density"],
    },
    {
        "id": "task_arithmetic",
        "name": "Task Arithmetic",
        "tagline": "Add weighted deltas from one or more donor models directly onto Model A.",
        "plain_english": (
            "Treats each donor's difference from Model A (or from reference Model C if provided) "
            "as a 'task vector', sums them with their donor weights, and adds the result to Model A."
        ),
        "when_to_use": (
            "Clean, fast way to stack traits from 2–4 related fine-tunes without trimming or "
            "random dropping—great when you want predictable multi-donor control."
        ),
        "formula_hint": "A + α·Σ wᵢ·(Mᵢ − base)",
        "requires_model_b": True,
        "requires_model_c": False,
        "supports_multi_donor": True,
        "params": [],
    },
    {
        "id": "breadcrumbs",
        "name": "Breadcrumbs",
        "tagline": "Cuts both extreme outlier spikes and tiny background noise from donor deltas.",
        "plain_english": (
            "Masks out the largest outlier weights (top Gamma fraction) that can cause artifacts "
            "AND the smallest noisy weights (bottom tail), keeping only the clean middle band "
            "of each donor's changes."
        ),
        "when_to_use": (
            "Reach for this when a donor model has a great aesthetic but introduces weird artifacts, "
            "color spikes, or instability in a regular merge."
        ),
        "formula_hint": "Filter(top γ, bottom tail) → Sum deltas",
        "requires_model_b": True,
        "requires_model_c": False,
        "supports_multi_donor": True,
        "params": ["density", "gamma"],
    },
    {
        "id": "della",
        "name": "DELLA",
        "tagline": "Smart magnitude-aware DARE: drops tiny weights more often while keeping strong ones.",
        "plain_english": (
            "Instead of dropping weights purely at random like DARE, DELLA ranks parameters by "
            "magnitude and gives smaller weights a higher drop chance (controlled by Density and Epsilon), "
            "then rescales and resolves sign conflicts."
        ),
        "when_to_use": (
            "An upgraded TIES/DARE hybrid for 2–4 donor merges when you want crisp feature preservation "
            "with minimal muddiness."
        ),
        "formula_hint": "MagPrune(density, ε) → Rescale → Elect Sign",
        "requires_model_b": True,
        "requires_model_c": False,
        "supports_multi_donor": True,
        "params": ["density", "epsilon"],
    },
    {
        "id": "nuslerp",
        "name": "NuSLERP",
        "tagline": "Normalized spherical blend with optional row-wise precision and multi-donor support.",
        "plain_english": (
            "An enhanced SLERP that normalizes directions cleanly and can optionally interpolate "
            "each weight row (neuron) independently so individual attention heads keep their natural scale."
        ),
        "when_to_use": (
            "Great alternative to SLERP when you want maximum sharpness and fine detail retention, "
            "or when blending more than two models spherically."
        ),
        "formula_hint": "Row-wise / Tensor Normalized SLERP",
        "requires_model_b": True,
        "requires_model_c": False,
        "supports_multi_donor": True,
        "params": ["nuslerp_rowwise"],
    },
    {
        "id": "model_stock",
        "name": "Model Stock",
        "tagline": "Automatically finds the geometric sweet spot between your base and fine-tuned donors.",
        "plain_english": (
            "Measures the cosine angle between your donor models relative to Model A (the anchor) "
            "and computes an adaptive pull toward their center—automatically backing off on layers "
            "where donors disagree."
        ),
        "when_to_use": (
            "Best when merging 2–4 checkpoints fine-tuned from the same base (like multiple epochs "
            "or variants of a realism model) for better generalization without manual tuning."
        ),
        "formula_hint": "t = (N·cos θ) / ((N−1)·cos θ + 1)",
        "requires_model_b": True,
        "requires_model_c": False,
        "supports_multi_donor": True,
        "params": [],
    },
]

MERGE_METHODS_BY_ID: dict[str, dict[str, Any]] = {m["id"]: m for m in MERGE_METHODS}

# ---------------------------------------------------------------------------
# 20 Individual SDXL / Pony UNet Blocks + Separate Text Encoders Slider
# ---------------------------------------------------------------------------

SDXL_BLOCKS: list[dict[str, str]] = [
    {"id": "BASE",  "label": "BASE",  "group": "composition", "description": "Text encoders (CLIP-L / CLIP-G), matching SuperMerger / Neo Merger BASE. In 20 Blocks mode this slider sets the text-encoder blend; the Text Encoders slider applies in Easy and Global modes"},
    {"id": "IN00",  "label": "IN00",  "group": "composition", "description": "Early encoder: high-res spatial layout & framing (includes time/label embeddings)"},
    {"id": "IN01",  "label": "IN01",  "group": "composition", "description": "Early encoder: broad edges & canvas proportions"},
    {"id": "IN02",  "label": "IN02",  "group": "composition", "description": "Early encoder: downsample transition & scene layout"},
    {"id": "IN03",  "label": "IN03",  "group": "anatomy",     "description": "Mid encoder: coarse subject structure"},
    {"id": "IN04",  "label": "IN04",  "group": "anatomy",     "description": "Mid encoder: body proportions & pose geometry"},
    {"id": "IN05",  "label": "IN05",  "group": "anatomy",     "description": "Mid encoder: limbs, posture & spatial relationships"},
    {"id": "IN06",  "label": "IN06",  "group": "anatomy",     "description": "Mid encoder: structural downsample transition"},
    {"id": "IN07",  "label": "IN07",  "group": "faces",       "description": "Deep encoder: semantic concepts & identity cues"},
    {"id": "IN08",  "label": "IN08",  "group": "faces",       "description": "Deep encoder: high-level facial & subject features"},
    {"id": "MID",   "label": "MID",   "group": "faces",       "description": "Bottleneck: core subject identity & global coherence"},
    {"id": "OUT00", "label": "OUT00", "group": "faces",       "description": "Deep decoder: subject identity & expression reconstruction"},
    {"id": "OUT01", "label": "OUT01", "group": "faces",       "description": "Deep decoder: facial structure & core semantic detail"},
    {"id": "OUT02", "label": "OUT02", "group": "style",       "description": "Mid decoder: artistic style & medium transition"},
    {"id": "OUT03", "label": "OUT03", "group": "style",       "description": "Mid decoder: primary style, rendering & surface feel"},
    {"id": "OUT04", "label": "OUT04", "group": "style",       "description": "Mid decoder: material texture, clothing & brushwork"},
    {"id": "OUT05", "label": "OUT05", "group": "style",       "description": "Mid decoder: fine surface texture & upsample"},
    {"id": "OUT06", "label": "OUT06", "group": "lighting",    "description": "Late decoder: lighting, shadows & tonal contrast"},
    {"id": "OUT07", "label": "OUT07", "group": "lighting",    "description": "Late decoder: color grading & skin micro-detail"},
    {"id": "OUT08", "label": "OUT08", "group": "lighting",    "description": "Late decoder: final sharpness, grain & crisp finish (includes the final output projection)"},
]

SDXL_BLOCK_IDS: list[str] = [b["id"] for b in SDXL_BLOCKS]

EASY_GROUPS: list[dict[str, Any]] = [
    {
        "id": "composition",
        "label": "Composition & Framing",
        "description": "Overall layout, camera framing, and scene proportions (BASE, IN00–IN02).",
        "blocks": ["BASE", "IN00", "IN01", "IN02"],
    },
    {
        "id": "anatomy",
        "label": "Anatomy & Structure",
        "description": "Body proportions, pose geometry, and structural layout (IN03–IN06).",
        "blocks": ["IN03", "IN04", "IN05", "IN06"],
    },
    {
        "id": "faces",
        "label": "Faces & Identity",
        "description": "Core subject identity, facial features, and semantic coherence (IN07–IN08, MID, OUT00–OUT01).",
        "blocks": ["IN07", "IN08", "MID", "OUT00", "OUT01"],
    },
    {
        "id": "style",
        "label": "Style & Texture",
        "description": "Rendering style, skin/fabric texture, and artistic medium (OUT02–OUT05).",
        "blocks": ["OUT02", "OUT03", "OUT04", "OUT05"],
    },
    {
        "id": "lighting",
        "label": "Lighting & Color",
        "description": "Lighting contrast, color palette, and fine finishing sharpness (OUT06–OUT08).",
        "blocks": ["OUT06", "OUT07", "OUT08"],
    },
]

EASY_GROUP_MAP: dict[str, list[str]] = {g["id"]: list(g["blocks"]) for g in EASY_GROUPS}


def expand_easy_to_blocks(easy_weights: dict[str, float], default: float = 1.0) -> dict[str, float]:
    """Expand 5 Easy semantic slider values into the 20 SDXL UNet block weights."""
    out = {bid: float(default) for bid in SDXL_BLOCK_IDS}
    for group_id, block_ids in EASY_GROUP_MAP.items():
        if group_id in easy_weights and easy_weights[group_id] is not None:
            val = float(easy_weights[group_id])
            for bid in block_ids:
                out[bid] = val
    return out


def resolve_block_weights(
    slider_mode: str,
    global_alpha: float,
    easy_weights: dict[str, float] | None = None,
    block_weights: dict[str, float] | None = None,
    text_encoder_weight: float | None = None,
    is_sd15: bool = False,
) -> tuple[dict[str, float], float]:
    """Resolve final per-block weights and text-encoder weight for merge or bake-in.

    - For SD 1.5, block sliders are disabled and global_alpha applies uniformly.
    - In 'global' mode, every UNet block uses global_alpha.
    - In 'easy' mode, Easy semantic sliders expand to the 20 UNet blocks.
    - In 'blocks' mode, explicit 20-block values are used (falling back to global_alpha).
    """
    te_w = float(global_alpha if text_encoder_weight is None else text_encoder_weight)
    if is_sd15 or slider_mode == "global":
        return {bid: float(global_alpha) for bid in SDXL_BLOCK_IDS}, te_w
    if slider_mode == "easy":
        return expand_easy_to_blocks(easy_weights or {}, default=float(global_alpha)), te_w
    # "blocks" mode
    out = {bid: float(global_alpha) for bid in SDXL_BLOCK_IDS}
    for bid, val in (block_weights or {}).items():
        if bid in out and val is not None:
            out[bid] = float(val)
    return out, te_w


# ---------------------------------------------------------------------------
# Key -> SDXL Block Classifier (Checkpoints & Kohya/PEFT LoRAs)
# ---------------------------------------------------------------------------

_CKPT_IN_RE = re.compile(r"(?:model\.diffusion_model\.|unet\.)?input_blocks[._](\d+)[._]")
_CKPT_OUT_RE = re.compile(r"(?:model\.diffusion_model\.|unet\.)?output_blocks[._](\d+)[._]")

# Diffusers / Kohya SDXL UNet down_blocks (3 stages x 3 slots = 0..8) and up_blocks (3 stages x 3 slots = 0..8)
_LORA_DOWN_RE = re.compile(r"down_blocks[._](\d+)[._](resnets|attentions|downsamplers)[._](\d+)")
_LORA_UP_RE = re.compile(r"up_blocks[._](\d+)[._](resnets|attentions|upsamplers)[._](\d+)")

# Text encoder keys: checkpoint (conditioner / cond_stage_model), Kohya (lora_te, lora_te1, lora_te2),
# Diffusers / PEFT (text_encoder, text_encoder_2, base_model.model.text_encoder...).
_TE_RE = re.compile(
    r"(?:^|\.)(?:conditioner|cond_stage_model|text_encoder|text_encoder_2|text_model)\."
    r"|(?:^|\.)lora_te\d?_"
    r"|^lora_te"
)
# time_embed / label_emb, including Kohya underscore-flattened names and Diffusers aliases
_TIME_LABEL_RE = re.compile(
    r"(?:^|[._])(?:time_embed|label_emb|time_embedding|add_embedding)(?:[._]|$)"
)
# Final UNet output projection: "model.diffusion_model.out.N", "unet.out.N", "lora_unet_out_N_...",
# Diffusers "conv_out" / "conv_norm_out". Checked after output_blocks so those never match.
_FINAL_OUT_RE = re.compile(
    r"(?:^|\.)(?:model\.)?(?:diffusion_model|unet)\.out\."
    r"|(?:^|\.)lora_unet_out_\d"
    r"|(?:^|[._])conv_(?:norm_)?out(?:[._]|$)"
)
_CONV_IN_RE = re.compile(r"(?:^|[._])conv_in(?:[._]|$)")


def _is_text_encoder_key(key: str) -> bool:
    if key.startswith((
        "conditioner.",
        "cond_stage_model.",
        "lora_te",
        "text_encoder",
    )):
        return True
    return bool(_TE_RE.search(key))


def classify_sdxl_key(key: str) -> str:
    """Classify a checkpoint or LoRA key into one of the 20 SDXL blocks ('BASE', 'IN00'–'IN08',
    'MID', 'OUT00'–'OUT08'), 'VAE', or 'OTHER'.

    SuperMerger / Neo Merger SDXL block mapping (so imported recipes match 1:1):
      - BASE            -> CLIP-L / CLIP-G text encoders
      - time_embed / label_emb (and Diffusers time_embedding / add_embedding) -> IN00
      - out.* (final output norm/conv, Diffusers conv_norm_out / conv_out)     -> OUT08
    """
    # Text Encoders -> BASE (SuperMerger / Neo Merger convention)
    if _is_text_encoder_key(key):
        return "BASE"

    # VAE
    if key.startswith(("first_stage_model.", "vae.")):
        return "VAE"

    # Standard A1111/Comfy/Forge UNet checkpoint keys
    m = _CKPT_IN_RE.search(key)
    if m:
        idx = int(m.group(1))
        return f"IN{min(max(idx, 0), 8):02d}"

    if "middle_block." in key or "middle_block_" in key or "mid_block" in key:
        return "MID"

    m = _CKPT_OUT_RE.search(key)
    if m:
        idx = int(m.group(1))
        return f"OUT{min(max(idx, 0), 8):02d}"

    # Kohya / PEFT / diffusers UNet block naming for SDXL
    m = _LORA_DOWN_RE.search(key)
    if m:
        stage, kind, sub = int(m.group(1)), m.group(2), int(m.group(3))
        if kind == "downsamplers":
            slot = stage * 3 + 3
        else:
            slot = stage * 3 + 1 + sub
        return f"IN{min(max(slot, 0), 8):02d}"

    m = _LORA_UP_RE.search(key)
    if m:
        stage, kind, sub = int(m.group(1)), m.group(2), int(m.group(3))
        if kind == "upsamplers":
            slot = stage * 3 + 2
        else:
            slot = stage * 3 + sub
        return f"OUT{min(max(slot, 0), 8):02d}"

    # time_embed / label_emb -> IN00 (SuperMerger: "TIME"/"LABEL" -> IN00)
    if _TIME_LABEL_RE.search(key):
        return "IN00"

    # UNet final output projection out.* -> OUT08 (SuperMerger: "OUT9" -> OUT08)
    if _FINAL_OUT_RE.search(key):
        return "OUT08"

    # Diffusers conv_in lives in IN00 (checkpoint input_blocks.0.0)
    if _CONV_IN_RE.search(key):
        return "IN00"

    # Other UNet keys outside the named blocks
    if key.startswith(("model.diffusion_model.", "unet.", "lora_unet_")):
        return "OTHER"

    return "OTHER"


# ---------------------------------------------------------------------------
# Built-In Conceptual Goal Presets (Checkpoint Merge & LoRA Bake-in)
# ---------------------------------------------------------------------------

GOAL_PRESETS: list[dict[str, Any]] = [
    {
        "id": "person_likeness",
        "label": "Person / Likeness",
        "description": "Locks in facial identity & expression while keeping outfits, poses, and backgrounds flexible.",
        "text_encoder_weight": 0.45,
        "easy_weights": {
            "composition": 0.15,
            "anatomy": 0.35,
            "faces": 0.95,
            "style": 0.30,
            "lighting": 0.20,
        },
        "block_weights": {
            "BASE": 0.10, "IN00": 0.10, "IN01": 0.15, "IN02": 0.20,
            "IN03": 0.30, "IN04": 0.35, "IN05": 0.35, "IN06": 0.45,
            "IN07": 0.85, "IN08": 0.95, "MID": 1.00, "OUT00": 1.00, "OUT01": 0.90,
            "OUT02": 0.35, "OUT03": 0.30, "OUT04": 0.25, "OUT05": 0.25,
            "OUT06": 0.20, "OUT07": 0.25, "OUT08": 0.20,
        },
    },
    {
        "id": "skin_eye_details",
        "label": "Skin & Eye Details",
        "description": "High-frequency pores, iris detail, hair strands, and crisp finish without bleeding faces or layout.",
        "text_encoder_weight": 0.10,
        "easy_weights": {
            "composition": 0.00,
            "anatomy": 0.10,
            "faces": 0.25,
            "style": 0.75,
            "lighting": 1.00,
        },
        "block_weights": {
            "BASE": 0.00, "IN00": 0.00, "IN01": 0.00, "IN02": 0.05,
            "IN03": 0.05, "IN04": 0.05, "IN05": 0.10, "IN06": 0.10,
            "IN07": 0.15, "IN08": 0.20, "MID": 0.20, "OUT00": 0.30, "OUT01": 0.45,
            "OUT02": 0.55, "OUT03": 0.65, "OUT04": 0.80, "OUT05": 0.90,
            "OUT06": 0.95, "OUT07": 1.00, "OUT08": 1.00,
        },
    },
    {
        "id": "pose_action",
        "label": "Pose & Action",
        "description": "Transfers posture, framing, limb structure, and spatial layout without memorizing faces or surface style.",
        "text_encoder_weight": 0.35,
        "easy_weights": {
            "composition": 0.85,
            "anatomy": 1.00,
            "faces": 0.40,
            "style": 0.15,
            "lighting": 0.10,
        },
        "block_weights": {
            "BASE": 0.75, "IN00": 0.85, "IN01": 0.90, "IN02": 0.95,
            "IN03": 1.00, "IN04": 1.00, "IN05": 1.00, "IN06": 0.95,
            "IN07": 0.55, "IN08": 0.40, "MID": 0.45, "OUT00": 0.35, "OUT01": 0.25,
            "OUT02": 0.15, "OUT03": 0.15, "OUT04": 0.10, "OUT05": 0.10,
            "OUT06": 0.10, "OUT07": 0.10, "OUT08": 0.10,
        },
    },
    {
        "id": "style_lighting",
        "label": "Style & Lighting",
        "description": "Aesthetic, brushwork, color grading, and photographic lighting without overriding subject identity.",
        "text_encoder_weight": 0.30,
        "easy_weights": {
            "composition": 0.20,
            "anatomy": 0.20,
            "faces": 0.30,
            "style": 0.95,
            "lighting": 1.00,
        },
        "block_weights": {
            "BASE": 0.20, "IN00": 0.20, "IN01": 0.25, "IN02": 0.25,
            "IN03": 0.15, "IN04": 0.15, "IN05": 0.20, "IN06": 0.20,
            "IN07": 0.20, "IN08": 0.20, "MID": 0.25, "OUT00": 0.35, "OUT01": 0.45,
            "OUT02": 0.85, "OUT03": 0.95, "OUT04": 1.00, "OUT05": 1.00,
            "OUT06": 1.00, "OUT07": 1.00, "OUT08": 0.95,
        },
    },
    {
        "id": "balanced",
        "label": "Balanced",
        "description": "Even full-model blend (0.50 for Checkpoint Merge, 1.00 for LoRA Bake-in).",
        "text_encoder_weight": 0.50,
        "bake_text_encoder_weight": 1.00,
        "easy_weights": {
            "composition": 0.50, "anatomy": 0.50, "faces": 0.50, "style": 0.50, "lighting": 0.50,
        },
        "bake_easy_weights": {
            "composition": 1.00, "anatomy": 1.00, "faces": 1.00, "style": 1.00, "lighting": 1.00,
        },
        "block_weights": {bid: 0.50 for bid in SDXL_BLOCK_IDS},
        "bake_block_weights": {bid: 1.00 for bid in SDXL_BLOCK_IDS},
    },
]


def get_catalog_payload() -> dict[str, Any]:
    return {
        "methods": MERGE_METHODS,
        "blocks": SDXL_BLOCKS,
        "easy_groups": EASY_GROUPS,
        "goal_presets": GOAL_PRESETS,
        "precisions": ["fp16", "bf16", "fp32"],
    }
