"""GPU / VRAM detection via nvidia-smi and safe Kohya memory profiling."""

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
    """Return safe Kohya SDXL memory settings for the detected VRAM tier."""
    if vram_gb >= 40.0:
        return {
            "tier": "high_vram",
            "train_batch_size": 2,
            "mixed_precision": "bf16",
            "save_precision": "bf16",
            "sdpa": True,
            "gradient_checkpointing": True,
            "cache_latents": True,
            "cache_latents_to_disk": True,
            "optimizer_type": "AdamW8bit",
            "full_bf16": False,
            "note": "40+ GB GPU detected — batch size 2 with bf16 + SDPA + latent caching.",
        }
    if vram_gb >= 20.0:
        return {
            "tier": "standard_24gb",
            "train_batch_size": 1,
            "mixed_precision": "bf16",
            "save_precision": "bf16",
            "sdpa": True,
            "gradient_checkpointing": True,
            "cache_latents": True,
            "cache_latents_to_disk": True,
            "optimizer_type": "AdamW8bit",
            "full_bf16": False,
            "note": "24 GB GPU tier — batch size 1 with gradient checkpointing, bf16, SDPA, and AdamW8bit.",
        }
    return {
        "tier": "low_vram_or_dev",
        "train_batch_size": 1,
        "mixed_precision": "bf16",
        "save_precision": "bf16",
        "sdpa": True,
        "gradient_checkpointing": True,
        "cache_latents": True,
        "cache_latents_to_disk": True,
        "optimizer_type": "AdamW8bit",
        "full_bf16": True,
        "note": "Conservative low-VRAM / dev profile — batch size 1, full bf16, gradient checkpointing, and latent caching.",
    }
