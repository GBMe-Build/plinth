"""GPU / VRAM detection via nvidia-smi and unified SDXL VRAM tier profiling."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any


def detect_gpu() -> dict[str, Any]:
    """Detect NVIDIA GPU name and VRAM via nvidia-smi, with CPU/Dev Mode fallback."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return {
            "available": False,
            "name": "CPU / Dev Mode",
            "vram_total_mb": 0,
            "vram_free_mb": 0,
            "vram_gb": 0.0,
            "label": "CPU / Dev Mode",
            "memory_profile": get_memory_profile(0.0),
        }

    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(proc.stderr.strip() or "nvidia-smi returned no GPU")

        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0]
        total_mb = int(float(parts[1]))
        free_mb = int(float(parts[2])) if len(parts) > 2 else total_mb
        vram_gb = round(total_mb / 1024.0, 1)
        return {
            "available": True,
            "name": name,
            "vram_total_mb": total_mb,
            "vram_free_mb": free_mb,
            "vram_gb": vram_gb,
            "label": f"{name} ({int(round(vram_gb))} GB VRAM)",
            "memory_profile": get_memory_profile(vram_gb),
        }
    except Exception:
        return {
            "available": False,
            "name": "CPU / Dev Mode",
            "vram_total_mb": 0,
            "vram_free_mb": 0,
            "vram_gb": 0.0,
            "label": "CPU / Dev Mode",
            "memory_profile": get_memory_profile(0.0),
        }


def get_memory_profile(vram_gb: float) -> dict[str, Any]:
    """Return unified SDXL memory & training tier settings for the detected VRAM.

    All tiers target effective_batch = 2 and ~1,800 optimizer steps for Person runs:
      - >= 40 GB (L40S / A100 / H100): batch 2, accum 1, adamw_fused, grad_ckpt False, fp32 preview VAE
      - 20-39 GB (3090 / 4090 / A5000): batch 1, accum 2, adamw8bit, grad_ckpt True, fp32 preview VAE
      - 15-19 GB (16 GB class): batch 1, accum 2, adamw8bit, grad_ckpt True, VAE batch 2, bf16 preview VAE, 1024x1024 bucket cap
      - < 15 GB (12 GB class / dev): batch 1, accum 2, adafactor, grad_ckpt True, frozen/cached TEs (te_lr=0, unet_lr=1.2e-4), VAE batch 2, bf16 preview VAE, 1024x1024 bucket cap
    """
    if vram_gb >= 40.0:
        return {
            "tier": "high_vram",
            "train_batch_size": 2,
            "grad_accum_steps": 1,
            "effective_batch_size": 2,
            "mixed_precision": "bf16",
            "save_precision": "bf16",
            "sdpa": True,
            "gradient_checkpointing": False,
            "cache_latents": True,
            "cache_latents_to_disk": True,
            "vae_encode_batch": 4,
            "preview_vae_dtype": "fp32",
            "max_bucket_area": 0,
            "optimizer_type": "adamw_fused",
            "full_bf16": False,
            "freeze_te_default": False,
            "note": "40+ GB GPU tier — batch 2 (accum 1), adamw_fused, grad checkpointing off, bf16 base / fp32 LoRA, fp32 preview VAE.",
        }
    if vram_gb >= 20.0:
        return {
            "tier": "standard_24gb",
            "train_batch_size": 1,
            "grad_accum_steps": 2,
            "effective_batch_size": 2,
            "mixed_precision": "bf16",
            "save_precision": "bf16",
            "sdpa": True,
            "gradient_checkpointing": True,
            "cache_latents": True,
            "cache_latents_to_disk": True,
            "vae_encode_batch": 4,
            "preview_vae_dtype": "fp32",
            "max_bucket_area": 0,
            "optimizer_type": "adamw8bit",
            "full_bf16": False,
            "freeze_te_default": False,
            "note": "20–39 GB GPU tier — batch 1 × 2 grad accum (eff. batch 2), adamw8bit, grad checkpointing on, fp32 preview VAE.",
        }
    if vram_gb >= 15.0:
        return {
            "tier": "mid_16gb",
            "train_batch_size": 1,
            "grad_accum_steps": 2,
            "effective_batch_size": 2,
            "mixed_precision": "bf16",
            "save_precision": "bf16",
            "sdpa": True,
            "gradient_checkpointing": True,
            "cache_latents": True,
            "cache_latents_to_disk": True,
            "vae_encode_batch": 2,
            "preview_vae_dtype": "bf16",
            "max_bucket_area": 1024 * 1024,
            "optimizer_type": "adamw8bit",
            "full_bf16": False,
            "freeze_te_default": False,
            "note": "16 GB GPU tier — batch 1 × 2 grad accum (eff. batch 2), adamw8bit, grad checkpointing on, 1024×1024 bucket cap, bf16 preview VAE.",
        }
    return {
        "tier": "low_12gb_or_dev",
        "train_batch_size": 1,
        "grad_accum_steps": 2,
        "effective_batch_size": 2,
        "mixed_precision": "bf16",
        "save_precision": "bf16",
        "sdpa": True,
        "gradient_checkpointing": True,
        "cache_latents": True,
        "cache_latents_to_disk": True,
        "vae_encode_batch": 2,
        "preview_vae_dtype": "bf16",
        "max_bucket_area": 1024 * 1024,
        "optimizer_type": "adafactor",
        "full_bf16": True,
        "freeze_te_default": True,
        "default_unet_lr_frozen_te": 1.2e-4,
        "note": "12 GB / low-VRAM tier — batch 1 × 2 grad accum (eff. batch 2), adafactor, frozen/cached TEs (unet_lr 1.2e-4), 1024×1024 bucket cap, bf16 preview VAE.",
    }
