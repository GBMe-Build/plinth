"""Dataset Guide, auto-scaled Kohya hyperparameters, and TOML/sample prompt generation."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Optional

from app.config import DEFAULT_CHECKPOINT
from app.services.gpu import get_memory_profile
from app.services.imaging import snap_to_64

DATASET_GUIDES: dict[str, dict[str, Any]] = {
    "person": {
        "id": "person",
        "label": "Person / Character",
        "subtitle": "Faces, likeness, and consistent identity across scenes",
        "sweet_spot_min": 20,
        "sweet_spot_max": 40,
        "hard_min": 10,
        "fewer_note": (
            "10–19 photos still works for a clean likeness, but the LoRA is more likely to memorize "
            "specific outfits, angles, or backgrounds if variety is low."
        ),
        "more_note": (
            "40–80 photos builds stronger flexibility across poses, expressions, and lighting—as long "
            "as every photo is sharp (weak or repetitive shots dilute likeness)."
        ),
        "caption_strategy": (
            "Strips fixed identity tags (hair color, eye color, skin tone, facial traits) so your trigger "
            "word absorbs them, while keeping outfits, poses, lighting, and backgrounds described."
        ),
    },
    "detail": {
        "id": "detail",
        "label": "Detail / Feature (Skin, Eyes, Anatomy)",
        "subtitle": "Fine textures, realistic skin pores, eyes, or specific anatomy",
        "sweet_spot_min": 30,
        "sweet_spot_max": 60,
        "hard_min": 15,
        "fewer_note": (
            "15–29 photos risks bleeding individual people's faces or body types into the detail "
            "instead of isolating the texture or feature itself."
        ),
        "more_note": (
            "60–100+ photos helps the model generalize the detail cleanly across completely different "
            "subjects, lighting conditions, and camera distances."
        ),
        "caption_strategy": (
            "Describes the person, pose, and scene normally while stripping over-description of the target "
            "detail so the LoRA isolates that texture across any subject."
        ),
    },
    "style": {
        "id": "style",
        "label": "Style / Lighting / Aesthetic",
        "subtitle": "Photographic mood, color grading, lens look, or artistic aesthetic",
        "sweet_spot_min": 40,
        "sweet_spot_max": 80,
        "hard_min": 20,
        "fewer_note": (
            "20–39 photos can lock onto the specific subjects in your dataset rather than learning "
            "a versatile visual style."
        ),
        "more_note": (
            "80+ varied photos produces a much cleaner, flexible aesthetic that transfers cleanly "
            "to any prompt or subject."
        ),
        "caption_strategy": (
            "Strips lighting, camera, color-grade, and mood words so the trigger absorbs the look, "
            "while describing every subject and scene in full."
        ),
    },
    "pose": {
        "id": "pose",
        "label": "Pose / Concept",
        "subtitle": "Specific posture, framing, interaction, or repeatable concept",
        "sweet_spot_min": 20,
        "sweet_spot_max": 40,
        "hard_min": 12,
        "fewer_note": (
            "12–19 photos works for a narrow pose, but may struggle when combined with new camera "
            "angles, clothing, or body types."
        ),
        "more_note": (
            "40+ photos gives much better generalization across different people, outfits, and angles."
        ),
        "caption_strategy": (
            "Strips pose and action terms so your trigger captures the posture, while keeping the "
            "person's appearance and background described."
        ),
    },
}


def get_dataset_guide(goal: str) -> dict[str, Any]:
    return DATASET_GUIDES.get(goal, DATASET_GUIDES["person"])


def evaluate_dataset_readiness(goal: str, image_count: int) -> dict[str, Any]:
    """Return live dataset readiness meter state and plain-English guidance."""
    guide = get_dataset_guide(goal)
    s_min = guide["sweet_spot_min"]
    s_max = guide["sweet_spot_max"]
    hard_min = guide["hard_min"]

    if image_count <= 0:
        return {
            "status": "empty",
            "meter_percent": 0,
            "headline": f"Upload {s_min}–{s_max} photos for the {guide['label']} sweet spot",
            "adjustment_note": "Add photos below to calculate repeats, steps, and learning rates automatically.",
            "guide": guide,
        }

    if image_count < hard_min:
        pct = max(10, int((image_count / s_min) * 60))
        return {
            "status": "very_low",
            "meter_percent": pct,
            "headline": f"{image_count} photos — below recommended minimum ({hard_min}) for {guide['label']}",
            "adjustment_note": (
                "I've lowered the learning rate and capped repeats to reduce overfitting, "
                "but adding more varied photos will noticeably improve results."
            ),
            "guide": guide,
        }

    if image_count < s_min:
        pct = int(50 + ((image_count - hard_min) / max(1, s_min - hard_min)) * 30)
        return {
            "status": "low",
            "meter_percent": min(80, pct),
            "headline": f"{image_count} photos — slightly under the {s_min}–{s_max} sweet spot for {guide['label']}",
            "adjustment_note": (
                "I've lowered the learning rate slightly and increased repeats per photo to compensate "
                "while watching out for overfitting."
            ),
            "guide": guide,
        }

    if image_count <= s_max:
        pct = int(80 + ((image_count - s_min) / max(1, s_max - s_min)) * 20)
        return {
            "status": "sweet_spot",
            "meter_percent": min(100, pct),
            "headline": f"{image_count} photos — right in the {s_min}–{s_max} sweet spot for {guide['label']}!",
            "adjustment_note": "Balanced repeats and standard learning rates selected for clean convergence across 10 epochs.",
            "guide": guide,
        }

    return {
        "status": "large",
        "meter_percent": 100,
        "headline": f"{image_count} photos — large dataset (above {s_max}) for {guide['label']}",
        "adjustment_note": (
            "I've lowered repeats per photo (2–5) so Kohya sees rich variety without memorizing individual shots."
        ),
        "guide": guide,
    }


def trigger_keep_tokens(trigger_word: str) -> int:
    """Return Kohya keep_tokens for a trigger written as the leading comma-separated prefix."""
    segments = [seg for seg in (trigger_word or "").split(",") if seg.strip()]
    return max(1, len(segments))


def is_pony_checkpoint(model_family: str = "", checkpoint_name: str = "") -> bool:
    """Detect Pony-based checkpoints via unified detect_model_family()."""
    from app.services.safetensors_io import detect_model_family

    det = detect_model_family(
        filename=checkpoint_name or "",
        manual_override=model_family or None,
    )
    return det.get("family") == "pony"


def calculate_training_plan(
    project: dict[str, Any],
    image_count: int,
    gpu_info: dict[str, Any],
    overrides: Optional[dict[str, Any]] = None,
    mixed_orientations: bool = False,
) -> dict[str, Any]:
    """Auto-scale SDXL LoRA hyperparameters from goal, image count, and unified GPU VRAM tier."""
    goal = project.get("training_goal", "person")
    model_family = str(project.get("model_family") or "sdxl").strip().lower()
    guide = get_dataset_guide(goal)
    mem = gpu_info.get("memory_profile") or get_memory_profile(float(gpu_info.get("vram_gb", 0.0) or 0.0))

    n = max(1, int(image_count))

    # Goal baseline hyperparameters
    goal_presets: dict[str, dict[str, Any]] = {
        "person": {
            "network_dim": 32,
            # alpha = dim/2 (scale 0.5) keeps late epochs from overcooking into plastic / B&W results
            "network_alpha": 16,
            "unet_lr": 1e-4,
            "text_encoder_lr": 1e-5,
            "te_freeze_ratio": 0.5,
            "min_snr_gamma": 5.0,
            "lr_scheduler": "cosine",
            "loss_type": "huber",
            "huber_schedule": "snr",
            "huber_c": 0.1,
            "ip_noise_gamma": 0.05,
            "flip_aug": False,
            "network_dropout": 0.0,
            "enable_face_loss_mask": True,
            "face_loss_weight": 2.25,
            "ema_decay": 0.995,
            "noise_offset": 0.0,
            "shuffle_tags": True,
            "caption_tag_dropout_rate": 0.0,
            "target_steps": 1800,
            "use_locon": False,
            "conv_dim": 0,
            "conv_alpha": 0,
        },
        "detail": {
            "network_dim": 32,
            "network_alpha": 16,
            "unet_lr": 7e-5,
            "text_encoder_lr": 5e-6,
            "te_freeze_ratio": 0.1,
            "min_snr_gamma": 5.0,
            "lr_scheduler": "cosine",
            "loss_type": "huber",
            "huber_schedule": "snr",
            "huber_c": 0.1,
            "ip_noise_gamma": 0.05,
            "noise_offset": 0.0,
            "shuffle_tags": True,
            "caption_tag_dropout_rate": 0.0,
            "target_steps": 2600,
            "use_locon": True,
            "conv_dim": 16,
            "conv_alpha": 8,
        },
        "style": {
            "network_dim": 32,
            "network_alpha": 16,
            "unet_lr": 8e-5,
            "text_encoder_lr": 5e-6 if model_family == "sdxl" else 1e-5,
            "te_freeze_ratio": 0.4 if model_family == "sdxl" else 0.5,
            "min_snr_gamma": 5.0,
            "lr_scheduler": "cosine",
            "loss_type": "huber",
            "huber_schedule": "snr",
            "huber_c": 0.1,
            "ip_noise_gamma": 0.05,
            "noise_offset": 0.0,
            "shuffle_tags": True,
            "caption_tag_dropout_rate": 0.0,
            "target_steps": 2800,
            "use_locon": False,
            "conv_dim": 0,
            "conv_alpha": 0,
        },
        "pose": {
            "network_dim": 32,
            "network_alpha": 16,
            "unet_lr": 9e-5,
            "text_encoder_lr": 1.5e-5,
            "te_freeze_ratio": 0.0,
            "min_snr_gamma": 5.0,
            "lr_scheduler": "cosine",
            "loss_type": "mse",
            "noise_offset": 0.03,
            "shuffle_tags": False,
            "caption_tag_dropout_rate": 0.0,
            "target_steps": 2200,
            "use_locon": False,
            "conv_dim": 0,
            "conv_alpha": 0,
        },
    }
    base = dict(goal_presets.get(goal, goal_presets["person"]))
    batch_size = max(1, int(mem.get("train_batch_size", 1)))
    grad_accum_steps = max(1, int(mem.get("grad_accum_steps", max(1, math.ceil(2 / batch_size)))))
    effective_batch = max(1, batch_size * grad_accum_steps)
    epochs = 10

    # Auto-scale repeats and LR by dataset size (targeting effective_batch = 2 across all VRAM tiers)
    lr_scale = 1.0
    size_tier = "medium"
    if n <= 20:
        size_tier = "small"
        lr_scale = 0.85 if n < 12 else 1.0
        raw_repeats = round((base["target_steps"] * effective_batch) / (n * epochs))
        repeats = max(6, min(20, raw_repeats))
    elif n <= 50:
        size_tier = "medium"
        raw_repeats = round((base["target_steps"] * effective_batch) / (n * epochs))
        repeats = max(4, min(14, raw_repeats))
    else:
        size_tier = "large"
        raw_repeats = round((base["target_steps"] * effective_batch) / (n * epochs))
        repeats = max(2, min(5, raw_repeats))
        if n >= 80:
            epochs = 8

    if mem.get("freeze_te_default"):
        # 12GB / low-VRAM safety: keep TEs frozen/cached and compensate with slightly higher UNet LR
        frozen_unet_base = (
            float(mem.get("default_unet_lr_frozen_te", 1.2e-4))
            if goal == "person"
            else base["unet_lr"] * 1.2
        )
        unet_lr = round(frozen_unet_base * lr_scale, 7)
        te_lr = 0.0
        te_freeze_ratio = 0.0
    else:
        unet_lr = round(base["unet_lr"] * lr_scale, 7)
        te_lr = round(base["text_encoder_lr"] * lr_scale, 7)
        te_freeze_ratio = float(base.get("te_freeze_ratio", 0.0))

    # Kohya keep_tokens counts comma-separated caption segments, NOT words.
    # The trigger is always written as the first comma-delimited prefix ("<trigger>, ..."),
    # so keep exactly the trigger's own comma-separated segments (normally 1) — even when the
    # trigger phrase contains spaces (e.g. "holly hendrix"). Counting words used to lock the
    # following pose/framing tags in place and caused pose lock.
    trigger = (project.get("trigger_word") or "ohwx").strip()
    keep_tokens = trigger_keep_tokens(trigger)

    plan: dict[str, Any] = {
        "goal": goal,
        "goal_label": guide["label"],
        "model_family": model_family,
        "image_count": image_count,
        "size_tier": size_tier,
        "repeats": repeats,
        "epochs": epochs,
        "save_every_n_epochs": 1,
        "sample_every_n_epochs": 1,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": effective_batch,
        "unet_lr": unet_lr,
        "text_encoder_lr": te_lr,
        "te_freeze_ratio": te_freeze_ratio,
        "lr_scheduler": str(base.get("lr_scheduler", "cosine")),
        "lr_scheduler_num_cycles": 1,
        "lr_warmup_percent": 10,
        "loss_type": str(base.get("loss_type", "mse")),
        "huber_schedule": str(base.get("huber_schedule", "snr")),
        "huber_c": float(base.get("huber_c", 0.1)),
        "ip_noise_gamma": float(base.get("ip_noise_gamma", 0.0)),
        "flip_aug": bool(base.get("flip_aug", False)),
        "network_dropout": float(base.get("network_dropout", 0.0)),
        "enable_face_loss_mask": bool(base.get("enable_face_loss_mask", False)),
        "face_loss_weight": float(base.get("face_loss_weight", 2.25)),
        "ema_decay": float(base.get("ema_decay", 0.995)),
        "network_dim": base["network_dim"],
        "network_alpha": base["network_alpha"],
        "use_locon": base["use_locon"],
        "conv_dim": base["conv_dim"],
        "conv_alpha": base["conv_alpha"],
        "min_snr_gamma": base["min_snr_gamma"],
        "keep_tokens": keep_tokens,
        "shuffle_tags": bool(base.get("shuffle_tags", False)),
        "max_token_length": 225,
        "noise_offset": float(base.get("noise_offset", 0.03)),
        "caption_dropout_rate": 0.05,
        "caption_tag_dropout_rate": float(base.get("caption_tag_dropout_rate", 0.0)),
        "resolution_width": snap_to_64(project.get("target_width", 832)),
        "resolution_height": snap_to_64(project.get("target_height", 1152)),
        "enable_bucket": True,
        "bucket_no_upscale": True,
        "vram_tier": str(mem.get("tier", "low_12gb_or_dev")),
        "vae_encode_batch": int(mem.get("vae_encode_batch", 2)),
        "preview_vae_dtype": str(mem.get("preview_vae_dtype", "bf16")),
        "max_bucket_area": int(mem.get("max_bucket_area", 0)),
        "mixed_precision": mem.get("mixed_precision", "bf16"),
        "save_precision": mem.get("save_precision", "bf16"),
        "sdpa": bool(mem.get("sdpa", True)),
        "gradient_checkpointing": bool(mem.get("gradient_checkpointing", True)),
        "cache_latents": bool(mem.get("cache_latents", True)),
        "cache_latents_to_disk": bool(mem.get("cache_latents_to_disk", True)),
        "optimizer_type": mem.get("optimizer_type", "adamw8bit"),
        "full_bf16": bool(mem.get("full_bf16", False)),
        "gpu_note": mem.get("note", ""),
        "readiness": evaluate_dataset_readiness(goal, image_count),
    }

    if overrides:
        for key, val in overrides.items():
            if val is None:
                continue
            if key == "optimizer":
                if str(val).strip():
                    plan["optimizer_type"] = str(val).strip()
            elif key == "tag_dropout_rate":
                plan["caption_tag_dropout_rate"] = float(val)
            elif key == "gradient_checkpointing":
                if isinstance(val, bool):
                    plan["gradient_checkpointing"] = val
                elif str(val).lower() == "on":
                    plan["gradient_checkpointing"] = True
                elif str(val).lower() == "off":
                    plan["gradient_checkpointing"] = False
                # "auto" preserves the unified VRAM tier default
            elif key in plan:
                plan[key] = val
        if plan["use_locon"] and plan["conv_dim"] == 0:
            plan["conv_dim"] = 16
            plan["conv_alpha"] = 8
        elif not plan["use_locon"]:
            plan["conv_dim"] = 0
            plan["conv_alpha"] = 0

    # Migrate legacy saved overrides: older Plinth versions set keep_tokens = number of words in
    # the trigger. If a stored override matches that old word count, drop it back to the correct
    # comma-segment count so existing projects don't keep locking pose/framing tags.
    legacy_word_count = max(1, min(3, len(trigger.split())))
    if (
        overrides
        and overrides.get("keep_tokens") is not None
        and legacy_word_count > keep_tokens
        and int(plan["keep_tokens"]) == legacy_word_count
    ):
        plan["keep_tokens"] = keep_tokens
        plan["keep_tokens_migrated_from"] = legacy_word_count

    eff_batch = max(1, int(plan["batch_size"]) * max(1, int(plan["grad_accum_steps"])))
    plan["effective_batch_size"] = eff_batch
    steps_per_epoch = math.ceil((max(1, image_count) * plan["repeats"]) / eff_batch)
    total_steps = steps_per_epoch * plan["epochs"]
    saved_checkpoints = max(1, plan["epochs"] // max(1, plan["save_every_n_epochs"]))

    plan["steps_per_epoch"] = steps_per_epoch
    plan["total_steps"] = total_steps
    warmup_pct = float(plan.get("lr_warmup_percent", 0) or 0)
    plan["lr_warmup_steps"] = (
        max(1, round(total_steps * (warmup_pct / 100.0))) if warmup_pct > 0 else 0
    )
    plan["saved_checkpoints"] = saved_checkpoints
    if eff_batch > 1 and int(plan["grad_accum_steps"]) > 1:
        plan["summary_text"] = (
            f"{image_count} photos × {plan['repeats']} repeats ÷ eff. batch {eff_batch} "
            f"({plan['batch_size']}×{plan['grad_accum_steps']} accum) × {plan['epochs']} epochs "
            f"= {total_steps:,} steps, saving {saved_checkpoints} checkpoints to compare in Plinth Native"
        )
    elif eff_batch > 1:
        plan["summary_text"] = (
            f"{image_count} photos × {plan['repeats']} repeats ÷ batch {plan['batch_size']} "
            f"× {plan['epochs']} epochs = {total_steps:,} steps, saving {saved_checkpoints} checkpoints to compare in Plinth Native"
        )
    else:
        plan["summary_text"] = (
            f"{image_count} photos × {plan['repeats']} repeats × {plan['epochs']} epochs "
            f"= {total_steps:,} steps, saving {saved_checkpoints} checkpoints to compare in Plinth Native"
        )
    return plan

def build_default_sample_prompts(
    trigger_word: str,
    model_family: str = "sdxl",
    training_goal: str = "person",
    focus_note: str = "",
    width: int = 832,
    height: int = 1152,
    checkpoint_name: str = "",
) -> list[str]:
    """Generate family-adaptive SDXL / Pony / Illustrious per-epoch preview prompts.

    Uses diverse poses, angles, and framing so epoch previews reveal whether the LoRA kept
    pose freedom (pose lock shows up as every preview snapping to a dataset pose).
    """
    from app.services.safetensors_io import detect_model_family

    w = snap_to_64(width)
    h = snap_to_64(height)
    steps = DEFAULT_CHECKPOINT["default_steps"]
    fam = detect_model_family(filename=checkpoint_name or "", manual_override=model_family or None)["family"]
    trigger = (trigger_word or "").strip()
    lead = f"{trigger}, " if trigger else ""
    note_part = f", {focus_note.strip()}" if focus_note.strip() else ""
    lw, lh = (max(w, h), min(w, h))

    if fam == "pony":
        cfg = 4.5
        neg = "cartoon, anime, 3d render, plastic skin, blurry, deformed, bad anatomy, watermark"
        prefix = f"{lead}score_9, score_8_up, score_7_up, photo, realistic"
        tail = f" --n {neg} --w {w} --h {h} --s {steps} --l {cfg}"
        land_tail = f" --n {neg} --w {lw} --h {lh} --s {steps} --l {cfg}"
        if training_goal == "detail":
            bodies = [
                (f"{prefix}{note_part}, close-up portrait, natural window light, sharp focus, 85mm lens", tail, 1001),
                (f"{prefix}{note_part}, three-quarter view, head tilted slightly, outdoor overcast light, candid expression, fine texture", tail, 1002),
                (f"{prefix}{note_part}, profile view from the side, soft studio lighting, fine texture", tail, 1003),
            ]
        elif training_goal == "style":
            bodies = [
                (f"{prefix}{note_part}, portrait of a woman in a cozy cafe, natural candid moment", tail, 1001),
                (f"{prefix}{note_part}, city street at golden hour, cinematic depth of field", land_tail, 1002),
                (f"{prefix}{note_part}, full body shot of a man walking down a rainy street at night", tail, 1003),
            ]
        elif training_goal == "pose":
            bodies = [
                (f"{prefix}{note_part}, full body shot, studio neutral background, soft directional light", tail, 1001),
                (f"{prefix}{note_part}, medium wide shot, natural daylight outdoors, candid photo", land_tail, 1002),
                (f"{prefix}{note_part}, three-quarter view, looking over shoulder, indoor ambient light", tail, 1003),
            ]
        else:
            bodies = [
                (f"{prefix}{note_part}, close-up portrait, soft natural window light, looking at camera, 85mm lens", tail, 1001),
                (f"{prefix}{note_part}, three-quarter view, wearing a casual denim jacket, outdoor park in daylight, candid smile, shallow depth of field", tail, 1002),
                (f"{prefix}{note_part}, side-lit portrait, dramatic studio rim lighting, dark neutral background, head turned slightly, 85mm lens", tail, 1003),
            ]
    elif fam == "illustrious":
        cfg = 5.5
        neg = "lowres, bad anatomy, bad hands, worst quality, low quality, blurry, watermark, signature"
        prefix = f"{lead}masterpiece, best quality, newest"
        tail = f" --n {neg} --w {w} --h {h} --s {steps} --l {cfg}"
        land_tail = f" --n {neg} --w {lw} --h {lh} --s {steps} --l {cfg}"
        if training_goal == "detail":
            bodies = [
                (f"{prefix}{note_part}, close-up, portrait, soft window light, detailed texture, sharp focus", tail, 1001),
                (f"{prefix}{note_part}, three-quarter view, head tilt, outdoors, overcast light, candid expression", tail, 1002),
                (f"{prefix}{note_part}, profile, from side, studio lighting, fine detail", tail, 1003),
            ]
        elif training_goal == "style":
            bodies = [
                (f"{prefix}{note_part}, 1girl, cafe, sitting, warm lighting, depth of field", tail, 1001),
                (f"{prefix}{note_part}, scenery, city street, sunset, golden hour, cinematic lighting", land_tail, 1002),
                (f"{prefix}{note_part}, 1boy, full body, rainy street, night, reflections", tail, 1003),
            ]
        elif training_goal == "pose":
            bodies = [
                (f"{prefix}{note_part}, full body, simple background, soft lighting, standing", tail, 1001),
                (f"{prefix}{note_part}, wide shot, outdoors, daylight, dynamic pose", land_tail, 1002),
                (f"{prefix}{note_part}, three-quarter view, looking back, indoors, ambient light", tail, 1003),
            ]
        else:
            bodies = [
                (f"{prefix}{note_part}, upper body, portrait, looking at viewer, soft natural window light", tail, 1001),
                (f"{prefix}{note_part}, three-quarter view, denim jacket, park, daylight, smile, shallow depth of field", tail, 1002),
                (f"{prefix}{note_part}, side lighting, rim light, dark background, head turned, portrait", tail, 1003),
            ]
    else:
        # Standard SDXL: CFG 6.0 + natural-language prompts + general negative
        cfg = 6.0
        neg = "blurry, low quality, deformed, bad anatomy, artifacts, watermark"
        tail = f" --n {neg} --w {w} --h {h} --s {steps} --l {cfg}"
        land_tail = f" --n {neg} --w {lw} --h {lh} --s {steps} --l {cfg}"
        if training_goal == "detail":
            bodies = [
                (f"{lead}a sharp close-up portrait in natural window light, shot on an 85mm lens with fine natural texture{note_part}", tail, 1001),
                (f"{lead}a candid three-quarter view outdoors under soft overcast light, head tilted slightly with crisp detail{note_part}", tail, 1002),
                (f"{lead}a clean side profile in soft studio lighting showing fine texture and depth{note_part}", tail, 1003),
            ]
        elif training_goal == "style":
            bodies = [
                (f"{lead}a candid portrait of a woman in a cozy cafe with warm natural lighting{note_part}", tail, 1001),
                (f"{lead}a bustling city street at golden hour with cinematic depth of field{note_part}", land_tail, 1002),
                (f"{lead}a full-body shot of a person walking down a rain-slicked city street at night{note_part}", tail, 1003),
            ]
        elif training_goal == "pose":
            bodies = [
                (f"{lead}a full-body shot against a clean neutral studio background with soft directional light{note_part}", tail, 1001),
                (f"{lead}a medium wide candid shot outdoors in natural daylight{note_part}", land_tail, 1002),
                (f"{lead}a three-quarter view looking over the shoulder in warm indoor ambient light{note_part}", tail, 1003),
            ]
        else:
            bodies = [
                (f"{lead}a close-up portrait looking at the camera in soft natural window light, 85mm lens{note_part}", tail, 1001),
                (f"{lead}a candid three-quarter portrait wearing a casual denim jacket in an outdoor park in daylight, shallow depth of field{note_part}", tail, 1002),
                (f"{lead}a side-lit portrait with dramatic studio rim lighting against a dark neutral background, head turned slightly, 85mm lens{note_part}", tail, 1003),
            ]

    if training_goal == "person":
        return [f"{body}{t} --d {seed}" for body, t, seed in bodies[:3]]

    # Default to ONE preview prompt for non-person goals; users can add more on Step 4.
    return [f"{body}{t} --d {seed}" for body, t, seed in bodies[:1]]


_LEGACY_PONY_DEFAULT_RE = re.compile(
    r"^[^,]+,\s*(?:photo,\s*realistic|photorealistic photograph)\b.*--d\s+\d+\s*$",
    re.IGNORECASE,
)


def upgrade_legacy_sample_prompts(
    prompts: list[str],
    model_family: str = "sdxl",
    checkpoint_name: str = "",
) -> list[str]:
    """Add Pony score tags only to untouched legacy Plinth auto-generated prompts.

    Never overwrites user-edited prompts.
    """
    if not is_pony_checkpoint(model_family, checkpoint_name):
        return list(prompts)
    upgraded: list[str] = []
    for p in prompts:
        if "score_9" in p.lower() or not _LEGACY_PONY_DEFAULT_RE.match(p.strip()):
            upgraded.append(p)
            continue
        parts = [seg.strip() for seg in p.split(",")]
        if len(parts) > 1:
            parts = [parts[0], "score_9", "score_8_up", "score_7_up"] + parts[1:]
            upgraded.append(", ".join(parts))
        else:
            upgraded.append(p)
    return upgraded


# Schedulers whose shape depends on lr_scheduler_num_cycles (plain "cosine" does not).
CYCLIC_SCHEDULERS = {"cosine_with_restarts"}


def _toml_str(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\"')
    return f'"{escaped}"'


def generate_dataset_toml(
    project: dict[str, Any],
    subset_dir: Path,
    plan: dict[str, Any],
) -> str:
    """Generate a valid Kohya_ss dataset.toml file."""
    w = int(plan["resolution_width"])
    h = int(plan["resolution_height"])
    enable_bucket = "true" if plan.get("enable_bucket") else "false"
    repeats = int(plan["repeats"])
    keep_tokens = int(plan["keep_tokens"])
    batch_size = int(plan["batch_size"])
    caption_dropout = float(plan.get("caption_dropout_rate", 0.05) or 0.0)
    tag_dropout = float(plan.get("caption_tag_dropout_rate", 0.0) or 0.0)

    lines = [
        "[general]",
        "shuffle_caption = true",
        'caption_extension = ".txt"',
        f"keep_tokens = {keep_tokens}",
        "",
        "[[datasets]]",
        f"resolution = [{w}, {h}]",
        f"batch_size = {batch_size}",
        f"enable_bucket = {enable_bucket}",
        "min_bucket_reso = 512",
        "max_bucket_reso = 1536",
        "bucket_reso_steps = 64",
        f"bucket_no_upscale = {'true' if plan.get('bucket_no_upscale', True) else 'false'}",
        "",
        "  [[datasets.subsets]]",
        f"  image_dir = {_toml_str(str(subset_dir))}",
        f"  num_repeats = {repeats}",
        f"  keep_tokens = {keep_tokens}",
        f"  caption_dropout_rate = {caption_dropout}",
        f"  caption_tag_dropout_rate = {tag_dropout}",
        "",
    ]
    return "\n".join(lines)


def generate_training_toml(
    project: dict[str, Any],
    plan: dict[str, Any],
    dataset_toml_path: Path,
    output_dir: Path,
    sample_prompts_path: Optional[Path] = None,
    pretrained_model_override: Optional[str] = None,
) -> str:
    """Generate a valid Kohya_ss training_config.toml for sdxl_train_network.py."""
    slug = project["slug"]
    base_model = pretrained_model_override or project.get("base_model_path", "")
    vae_mode = project.get("vae_mode", "baked")
    vae_path = (project.get("vae_path") or "").strip()

    lines = [
        f"pretrained_model_name_or_path = {_toml_str(base_model)}",
        f"dataset_config = {_toml_str(str(dataset_toml_path))}",
        f"output_dir = {_toml_str(str(output_dir))}",
        f"output_name = {_toml_str(slug)}",
        'save_model_as = "safetensors"',
        f"save_precision = {_toml_str(plan['save_precision'])}",
        f"mixed_precision = {_toml_str(plan['mixed_precision'])}",
        "no_half_vae = true",
        f"max_train_epochs = {int(plan['epochs'])}",
        f"save_every_n_epochs = {int(plan['save_every_n_epochs'])}",
        f"network_module = {_toml_str('networks.lora')}",
        f"network_dim = {int(plan['network_dim'])}",
        f"network_alpha = {int(plan['network_alpha'])}",
        f"unet_lr = {plan['unet_lr']}",
        f"text_encoder_lr = {plan['text_encoder_lr']}",
        f"learning_rate = {plan['unet_lr']}",
        f"lr_scheduler = {_toml_str(plan['lr_scheduler'])}",
        f"max_token_length = {int(plan.get('max_token_length', 225))}",
        f"optimizer_type = {_toml_str(plan['optimizer_type'])}",
        f"min_snr_gamma = {float(plan['min_snr_gamma'])}",
        f"sdpa = {'true' if plan.get('sdpa', True) else 'false'}",
        f"gradient_checkpointing = {'true' if plan.get('gradient_checkpointing', True) else 'false'}",
        f"cache_latents = {'true' if plan.get('cache_latents', True) else 'false'}",
        f"cache_latents_to_disk = {'true' if plan.get('cache_latents_to_disk', True) else 'false'}",
        f"full_bf16 = {'true' if plan.get('full_bf16', False) else 'false'}",
        "max_data_loader_n_workers = 2",
        "persistent_data_loader_workers = true",
        "seed = 42",
    ]

    scheduler = str(plan["lr_scheduler"])
    if scheduler in CYCLIC_SCHEDULERS:
        lines.append(f"lr_scheduler_num_cycles = {int(plan.get('lr_scheduler_num_cycles', 1))}")

    warmup_steps = int(plan.get("lr_warmup_steps", 0) or 0)
    if warmup_steps > 0:
        lines.append(f"lr_warmup_steps = {warmup_steps}")

    noise_offset = float(plan.get("noise_offset", 0.0) or 0.0)
    if noise_offset > 0:
        lines.append(f"noise_offset = {noise_offset}")

    if vae_mode != "baked" and vae_path:
        lines.append(f"vae = {_toml_str(vae_path)}")

    if plan.get("use_locon") and int(plan.get("conv_dim", 0)) > 0:
        conv_dim = int(plan["conv_dim"])
        conv_alpha = int(plan.get("conv_alpha", max(1, conv_dim // 2)))
        lines.append(f'network_args = ["conv_dim={conv_dim}", "conv_alpha={conv_alpha}"]')

    if sample_prompts_path and int(plan.get("sample_every_n_epochs", 0)) > 0:
        lines.extend(
            [
                f"sample_prompts = {_toml_str(str(sample_prompts_path))}",
                f"sample_every_n_epochs = {int(plan['sample_every_n_epochs'])}",
                f"sample_sampler = {_toml_str(DEFAULT_CHECKPOINT['default_sampler'])}",
            ]
        )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plinth Native Goal-Specialized Training Routines (Phase C2)
# ---------------------------------------------------------------------------

TRAINING_ROUTINES: dict[str, dict[str, Any]] = {
    "person": {
        "id": "person",
        "label": "Person / Likeness (50% TE Freeze)",
        "summary": "Uniform UNet LoRA with Huber loss, both text encoders active at 1e-5 for the first 50% of epochs, then TEs frozen and offloaded for the second half to prevent overfitting.",
    },
    "detail": {
        "id": "detail",
        "label": "Skin & Eye Details",
        "summary": "High-res output block focus (OUT05-08) with low/mid noise timestep bias, TE frozen after Epoch 1, and Huber loss.",
    },
    "pose": {
        "id": "pose",
        "label": "Pose & Action",
        "summary": "Structure & composition block focus (IN03-06, BASE, IN00-02) with mid/high noise timestep bias.",
    },
    "style": {
        "id": "style",
        "label": "Style & Lighting",
        "summary": "Rendering block focus (OUT02-08) with gentle first-half TE then freeze, higher caption dropout, and subtle noise offset.",
    },
    "standard": {
        "id": "standard",
        "label": "Standard (Uniform)",
        "summary": "Uniform 1.0x LR across all SDXL blocks, uniform timestep sampling, single stage (classic baseline).",
    },
}


def resolve_training_routine(requested: Optional[str], training_goal: Optional[str]) -> str:
    """Resolve 'auto' or empty routine to the matching goal routine."""
    req = (requested or "").strip().lower()
    if req in TRAINING_ROUTINES:
        return req
    goal = (training_goal or "person").strip().lower()
    if goal in ("person", "character", "likeness", "face"):
        return "person"
    if goal in ("detail", "details", "skin", "anatomy", "eyes"):
        return "detail"
    if goal in ("pose", "action", "composition"):
        return "pose"
    if goal in ("style", "lighting", "aesthetic"):
        return "style"
    return "standard"
