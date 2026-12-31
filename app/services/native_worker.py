"""Plinth Native PyTorch + diffusers persistent inference worker.

Runs as a persistent subprocess inside Kohya's Python environment (with PYTHONPATH
prepending /workspace/plinth/native_extras and the Plinth repo root) so Plinth's
own lightweight venv never needs torch/diffusers.

Protocol:
  - Reads one JSON command per line from stdin.
  - Writes one JSON event/response per line to the original stdout handle (sys.stdout
    is redirected to sys.stderr so library logs/tqdm never corrupt IPC).
  - Checks a dedicated --cancel-flag file inside every denoising step callback for
    instant mid-step cancellation without stdin contention.
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import math
import os
import re
import random
import secrets
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

# Redirect stdout -> stderr immediately so third-party prints never corrupt JSON-lines IPC
_PROTO_OUT = sys.stdout
sys.stdout = sys.stderr

from PIL import Image, ImageFilter, ImageOps

from app.services.preference_steering import (
    DEFAULT_STEERING_STRENGTH,
    STEERING_VERSION,
    apply_pooled_steering_tensor,
    compute_steering_cutoff_step,
    compute_steering_direction,
    infer_model_family,
)
from app.services.native_prompt import (
    blend_face_crop_feathered,
    build_a1111_parameters,
    build_token_chunks,
    checkpoint_autov2,
    compute_aspect_preserving_crop_size,
    embed_png_parameters,
    extract_loras_and_clean_prompt,
    parse_weighted_prompt,
    to_compel_prompt,
)



def _lora_file_stamp(fpath: str) -> str:
    """Return '<st_mtime_ns>:<st_size>' for a LoRA file ('' if it cannot be stat'ed)."""
    try:
        st = os.stat(fpath)
    except OSError:
        return ""
    return f"{st.st_mtime_ns}:{st.st_size}"

class GenerationCancelled(Exception):
    """Raised inside step callback when the cancel flag is set."""


def emit(obj: dict[str, Any]) -> None:
    _PROTO_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTO_OUT.flush()


def round_to_8(value: float) -> int:
    return max(64, int(round(float(value) / 8.0)) * 8)


VRAM_TILING_THRESHOLD_BYTES = 12 * (1024 ** 3)  # Only tile/slice VAE on <12 GB GPUs
VRAM_FP32_VAE_THRESHOLD_BYTES = 16 * (1024 ** 3)  # Use fp32 VAE decode on >=16 GB SDXL GPUs


def should_enable_vae_tiling(total_vram_bytes: int) -> bool:
    """Return True only for low-VRAM (<12 GB) GPUs; avoids 3-5x slowdown and tile-edge softening on 24-48 GB GPUs."""
    return 0 < int(total_vram_bytes) < VRAM_TILING_THRESHOLD_BYTES


def should_upcast_vae(total_vram_bytes: int, arch: str) -> bool:
    """Use fp32 VAE upcast on SDXL when >=16 GB VRAM is available for crisp micro-detail and skin texture."""
    return str(arch or "").lower() == "sdxl" and int(total_vram_bytes) >= VRAM_FP32_VAE_THRESHOLD_BYTES


VRAM_HIGH_TIER_BYTES = 40 * (1024 ** 3)  # 40+ GB GPUs (L40S 48GB, A6000, A100/H100)
VRAM_RESIDENT_UPSCALE_FREE_BYTES = 8 * (1024 ** 3)  # Free VRAM margin to keep pipeline resident during spandrel


def _cuda_vram_info() -> tuple[int, int]:
    """Return (free_vram_bytes, total_vram_bytes) on CUDA, or (0, 0) on CPU / unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 0, 0
        if hasattr(torch.cuda, "mem_get_info"):
            free_b, total_b = torch.cuda.mem_get_info()
            free_b = int(free_b)
            total_b = int(total_b)
            # cudaMemGetInfo excludes blocks PyTorch's caching allocator reserved but is not
            # currently using. Those blocks are reusable by this process, so count them as free;
            # otherwise run 2+ of upscale can see an artificially low free_gb and drop tile
            # batching to 1 (or offload the pipeline) even though nothing new is using VRAM.
            try:
                reserved = int(torch.cuda.memory_reserved())
                allocated = int(torch.cuda.memory_allocated())
                free_b = min(total_b, free_b + max(0, reserved - allocated))
            except Exception:
                pass
            return free_b, total_b
        if hasattr(torch.cuda, "get_device_properties"):
            dev_idx = torch.cuda.current_device() if hasattr(torch.cuda, "current_device") else 0
            total_b = int(torch.cuda.get_device_properties(dev_idx).total_memory)
            return 0, total_b
    except Exception:
        pass
    return 0, 0


def _is_cuda_oom(exc: BaseException) -> bool:
    """Return True if exc (or its cause) represents a CUDA out-of-memory error."""
    cur: Optional[BaseException] = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cls_name = type(cur).__name__.lower()
        if "outofmemory" in cls_name:
            return True
        msg = str(cur).lower()
        if "out of memory" in msg or "cuda error: out of memory" in msg or "cublas_status_alloc_failed" in msg:
            return True
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return False


def _is_high_vram_gpu(total_vram_bytes: int) -> bool:
    return int(total_vram_bytes) >= VRAM_HIGH_TIER_BYTES


def should_keep_pipeline_resident_for_upscaler(free_vram_bytes: int, total_vram_bytes: int) -> bool:
    """Keep SDXL/Pony resident on CUDA during spandrel on 48GB+ GPUs when plenty of free VRAM remains."""
    return (
        _is_high_vram_gpu(total_vram_bytes)
        and int(free_vram_bytes) >= VRAM_RESIDENT_UPSCALE_FREE_BYTES
    )


def should_cache_spandrel_upscaler(total_vram_bytes: int) -> bool:
    """Cache the active spandrel upscaler on GPU on 48GB+ cards; keep load-and-drop on 12-24GB."""
    return _is_high_vram_gpu(total_vram_bytes)


def should_skip_full_cuda_flush(total_vram_bytes: int) -> bool:
    """Never skip the full CUDA release between generations.

    gc.collect() + synchronize + empty_cache + ipc_collect costs only ~10-30 ms, while skipping it
    on 48 GB GPUs let the caching allocator hoard large Hires Fix blocks across runs (33 GiB in use).
    """
    return False


def recommended_spandrel_tile_batch(
    free_vram_bytes: int,
    total_vram_bytes: int,
    tile_size: int = 512,
) -> int:
    """VRAM-gated batch size for same-size spandrel upscale tiles."""
    total = int(total_vram_bytes)
    free = int(free_vram_bytes)
    if total <= 0:
        return 1
    tile_scale = max(1, (max(256, int(tile_size)) // 512) ** 2)
    if _is_high_vram_gpu(total):
        if free > 0 and free < 6 * (1024 ** 3):
            return 1
        base = 6 if (free == 0 or free >= 12 * (1024 ** 3)) else 4
        return max(1, min(8, base // tile_scale))
    if total >= 16 * (1024 ** 3):
        if free > 0 and free < 4 * (1024 ** 3):
            return 1
        base = 2
        return max(1, base // tile_scale)
    return 1


def recommended_detail_tile_batch(free_vram_bytes: int, total_vram_bytes: int) -> int:
    """VRAM-gated batch size for 1024px img2img fine-detail tiles."""
    total = int(total_vram_bytes)
    free = int(free_vram_bytes)
    if total <= 0:
        return 1
    if _is_high_vram_gpu(total):
        if free > 0 and free < 8 * (1024 ** 3):
            return 1
        return 3 if (free == 0 or free >= 14 * (1024 ** 3)) else 2
    if total >= 22 * (1024 ** 3) and (free == 0 or free >= 10 * (1024 ** 3)):
        return 2
    return 1


def recommended_txt2img_batch_size(
    free_vram_bytes: int,
    total_vram_bytes: int,
    *,
    enable_hr: bool = False,
    width: int = 832,
    height: int = 1152,
) -> int:
    """VRAM-gated GPU batch size for multi-image txt2img generations."""
    total = int(total_vram_bytes)
    free = int(free_vram_bytes)
    if total <= 0:
        return 1
    pixels = max(1, int(width) * int(height))
    if _is_high_vram_gpu(total):
        if free > 0 and free < 8 * (1024 ** 3):
            return 1
        if enable_hr:
            return 2
        return 2 if pixels > 1280 * 1280 else 4
    if total >= 22 * (1024 ** 3):
        if enable_hr or (free > 0 and free < 8 * (1024 ** 3)):
            return 1
        return 2 if pixels <= 1024 * 1024 else 1
    return 1


def _repeat_cond_kwargs(cond_kwargs: dict[str, Any], batch_size: int) -> dict[str, Any]:
    """Repeat batch-1 conditioning tensors/strings to match an explicit image batch size."""
    if batch_size <= 1:
        return dict(cond_kwargs)
    out: dict[str, Any] = {}
    for k, v in cond_kwargs.items():
        if isinstance(v, str):
            out[k] = [v] * batch_size
        elif isinstance(v, list) and len(v) == 1:
            out[k] = v * batch_size
        elif hasattr(v, "shape") and hasattr(v, "repeat") and len(v.shape) >= 1 and int(v.shape[0]) == 1:
            reps = [batch_size] + [1] * (len(v.shape) - 1)
            out[k] = v.repeat(*reps)
        else:
            out[k] = v
    return out


def is_latent_upscaler(upscaler_name: str) -> bool:
    """Return True when the chosen Hires upscaler operates directly in latent space."""
    return (upscaler_name or "").strip().lower().startswith("latent")


def compute_hires_steps(
    base_steps: int,
    hr_second_pass_steps: int,
    denoising_strength: float,
) -> tuple[int, int]:
    """Compute (diffusers_num_inference_steps, actual_denoising_steps) matching Forge Neo / A1111 semantics.

    In diffusers img2img, actual steps executed = int(num_inference_steps * strength).
    - hr_second_pass_steps == 0: Forge runs int(base_steps * strength) steps -> pass base_steps directly.
    - hr_second_pass_steps > 0: Forge runs that exact number of denoising steps -> scale num_inference_steps
      up by 1/strength so diffusers executes the exact requested count instead of truncating to 4-5 steps.
    """
    strength = max(0.05, min(1.0, float(denoising_strength)))
    raw_hr = int(hr_second_pass_steps or 0)
    if raw_hr <= 0:
        diffusers_steps = max(1, int(base_steps))
        actual_steps = max(1, int(diffusers_steps * strength))
        return diffusers_steps, actual_steps

    target_actual = max(1, raw_hr)
    diffusers_steps = max(target_actual, int(math.ceil(target_actual / strength)))
    while int(diffusers_steps * strength) < target_actual:
        diffusers_steps += 1
    actual_steps = max(1, int(diffusers_steps * strength))
    return diffusers_steps, actual_steps


def resolve_seed(raw_seed: Any) -> int:
    """Return a fresh cryptographically random seed for <0/None, else the explicit non-negative seed."""
    if raw_seed is None or str(raw_seed).strip() == "":
        return secrets.randbelow(2**31 - 1) + 1
    val = int(raw_seed)
    if val < 0:
        return secrets.randbelow(2**31 - 1) + 1
    return val


def _vram_stats_mb() -> dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda": False, "allocated_mb": 0, "reserved_mb": 0, "total_mb": 0, "device_name": "CPU"}
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        return {
            "cuda": True,
            "allocated_mb": int(torch.cuda.memory_allocated(idx) // (1024 * 1024)),
            "reserved_mb": int(torch.cuda.memory_reserved(idx) // (1024 * 1024)),
            "total_mb": int(props.total_memory // (1024 * 1024)),
            "device_name": str(props.name),
        }
    except Exception:
        return {"cuda": False, "allocated_mb": 0, "reserved_mb": 0, "total_mb": 0, "device_name": "Unknown"}


def _detect_checkpoint_arch(path: str) -> str:
    """Return 'sdxl' or 'sd15' for a supported checkpoint, or raise a clear error for unsupported architectures."""
    from app.services.safetensors_io import detect_model_family

    det = detect_model_family(path=Path(path))
    arch = str(det.get("architecture") or "unknown").lower()
    fam = str(det.get("family") or "unknown").lower()
    if arch == "sd15" or fam == "sd15":
        return "sd15"
    if det.get("is_sdxl_compatible") or arch == "sdxl":
        return "sdxl"
    raise RuntimeError(
        f"Unsupported checkpoint architecture '{arch}' for '{Path(path).name}'. "
        "Plinth Native supports SDXL-family checkpoints (Standard SDXL, Pony, Illustrious/NoobAI) and SD 1.5; "
        "Flux, SD3, and unknown checkpoint architectures cannot be loaded."
    )


def _resolve_generation_clip_skip(req: dict[str, Any], ckpt_path: str) -> int:
    """Resolve generation clip_skip ('auto' -> 1 on Standard SDXL, 2 on Pony/Illustrious)."""
    from app.services.safetensors_io import resolve_clip_skip

    raw_cs = req.get("clip_skip", "auto")
    return resolve_clip_skip(
        raw_cs,
        model_family=req.get("model_family"),
        checkpoint_path=ckpt_path,
    )


def _latent_to_preview_b64(latents: Any, arch: str = "sdxl") -> Optional[str]:
    """Fast approximate latent-to-RGB tiny JPEG preview (no full VAE decode overhead)."""
    try:
        import numpy as np

        lat = latents[0].detach().float().cpu().numpy()  # (4, H, W)
        if arch == "sdxl":
            # Standard SDXL latent RGB projection matrix
            factors = np.array(
                [
                    [0.3448, 0.4168, 0.4395],
                    [-0.1953, -0.0290, 0.0250],
                    [0.1074, 0.0886, -0.0163],
                    [-0.3730, -0.2499, -0.2088],
                ],
                dtype=np.float32,
            )
            bias = np.array([0.085, 0.015, -0.025], dtype=np.float32)
        else:
            factors = np.array(
                [
                    [0.298, 0.207, 0.208],
                    [0.187, 0.286, 0.173],
                    [-0.158, 0.189, 0.264],
                    [-0.184, -0.271, -0.473],
                ],
                dtype=np.float32,
            )
            bias = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        rgb = np.einsum("chw,cd->hwc", lat, factors) + bias
        rgb = np.clip((rgb + 1.0) * 127.5, 0, 255).astype(np.uint8)
        img = Image.fromarray(rgb, mode="RGB")
        # Scale to ~384px max dimension for crisp live preview in the main output box
        max_dim = max(1, max(img.size))
        target_dim = 384
        if max_dim != target_dim:
            scale = target_dim / max_dim
            img = img.resize(
                (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))),
                Image.Resampling.BILINEAR,
            )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=72)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


# NVIDIA Align Your Steps (AYS) published SDXL 10-step noise schedule
AYS_SDXL_SIGMAS: tuple[float, ...] = (
    14.615,
    6.315,
    3.771,
    2.181,
    1.342,
    0.862,
    0.555,
    0.380,
    0.234,
    0.113,
    0.029,
)

_BETA_CDF_CACHE: dict[tuple[float, float], tuple[list[float], list[float]]] = {}


def _beta_ppf(q: float, alpha: float = 0.6, beta: float = 0.6) -> float:
    """Pure-Python inverse CDF (PPF) for Beta(alpha, beta) with zero scipy dependency.

    Uses t = sin^2(theta) substitution on [0, pi/2] so alpha=0.6, beta=0.6 endpoints are
    completely smooth and singularity-free.
    """
    qf = max(0.0, min(1.0, float(q)))
    if qf <= 0.0:
        return 0.0
    if qf >= 1.0:
        return 1.0

    key = (round(float(alpha), 6), round(float(beta), 6))
    cached = _BETA_CDF_CACHE.get(key)
    if cached is None:
        steps = 256
        half_pi = math.pi * 0.5
        a2 = 2.0 * float(alpha) - 1.0
        b2 = 2.0 * float(beta) - 1.0
        ts: list[float] = [0.0]
        cdfs: list[float] = [0.0]

        def _integrand(theta: float) -> float:
            s = math.sin(theta)
            c = math.cos(theta)
            if s <= 0.0 or c <= 0.0:
                return 0.0
            return 2.0 * (s ** a2) * (c ** b2)

        acc = 0.0
        h = half_pi / steps
        prev_val = _integrand(0.0)
        for i in range(1, steps + 1):
            th_mid = (i - 0.5) * h
            th_end = i * h
            mid_val = _integrand(th_mid)
            end_val = _integrand(th_end)
            acc += (h / 6.0) * (prev_val + 4.0 * mid_val + end_val)
            ts.append(math.sin(th_end) ** 2)
            cdfs.append(acc)
            prev_val = end_val

        total = cdfs[-1] if cdfs[-1] > 0.0 else 1.0
        cdfs = [v / total for v in cdfs]
        cdfs[-1] = 1.0
        ts[-1] = 1.0
        cached = (ts, cdfs)
        _BETA_CDF_CACHE[key] = cached

    ts, cdfs = cached
    lo, hi = 0, len(cdfs) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if cdfs[mid] < qf:
            lo = mid
        else:
            hi = mid
    c0, c1 = cdfs[lo], cdfs[hi]
    if c1 <= c0:
        return ts[lo]
    frac = (qf - c0) / (c1 - c0)
    return ts[lo] + frac * (ts[hi] - ts[lo])


def _default_sdxl_full_sigmas(num_train_timesteps: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012) -> list[float]:
    """Compute ascending SDXL scaled-linear DDPM sigma table of length num_train_timesteps."""
    n = max(2, int(num_train_timesteps))
    bs = math.sqrt(float(beta_start))
    be = math.sqrt(float(beta_end))
    alpha_bar = 1.0
    sigmas: list[float] = []
    for i in range(n):
        b = (bs + (be - bs) * (i / float(n - 1))) ** 2
        alpha_bar *= max(1e-12, 1.0 - b)
        sigmas.append(math.sqrt(max(1e-12, (1.0 - alpha_bar) / alpha_bar)))
    return sigmas


def _interp_sigma_table(full_sigmas: list[float], t_pos: float) -> float:
    """Linearly interpolate ascending full_sigmas at continuous index t_pos in [0, len-1]."""
    n = len(full_sigmas)
    if n == 0:
        return 0.0
    p = max(0.0, min(float(n - 1), float(t_pos)))
    lo = int(math.floor(p))
    hi = min(n - 1, lo + 1)
    frac = p - lo
    return full_sigmas[lo] * (1.0 - frac) + full_sigmas[hi] * frac


def compute_schedule_sigmas(
    schedule_name: str,
    num_steps: int,
    full_sigmas: Optional[list[float]] = None,
    *,
    rho_karras: float = 7.0,
    rho_poly: float = 2.0,
    beta_alpha: float = 0.6,
    beta_beta: float = 0.6,
) -> list[float]:
    """Compute descending sigma schedule of length num_steps + 1 (ending with 0.0).

    Supports: Automatic, Normal, Karras, Exponential, SGM Uniform, Polyexponential, Beta, AYS, Simple.
    """
    n = max(1, int(num_steps))
    table = list(full_sigmas) if full_sigmas else _default_sdxl_full_sigmas()
    if len(table) < 2:
        table = _default_sdxl_full_sigmas()
    s_min = max(1e-6, float(table[0]))
    s_max = max(s_min + 1e-6, float(table[-1]))
    sch = (schedule_name or "Automatic").strip().lower()
    t_max = float(len(table) - 1)

    if n == 1:
        return [s_max, 0.0]

    if sch == "karras":
        inv_rho = 1.0 / float(rho_karras)
        min_inv = s_min ** inv_rho
        max_inv = s_max ** inv_rho
        vals = [(max_inv + (i / float(n - 1)) * (min_inv - max_inv)) ** float(rho_karras) for i in range(n)]
        return vals + [0.0]

    if sch == "exponential":
        log_max = math.log(s_max)
        log_min = math.log(s_min)
        vals = [math.exp(log_max + (i / float(n - 1)) * (log_min - log_max)) for i in range(n)]
        return vals + [0.0]

    if sch == "polyexponential":
        # k-diffusion get_sigmas_polyexponential with polynomial curvature rho_poly (default 2.0
        # so Polyexponential is genuinely distinct from pure Exponential rho=1.0).
        log_max = math.log(s_max)
        log_min = math.log(s_min)
        vals = []
        for i in range(n):
            ramp = (1.0 - (i / float(n - 1))) ** float(rho_poly)
            vals.append(math.exp(ramp * (log_max - log_min) + log_min))
        return vals + [0.0]

    if sch == "beta":
        # k-diffusion / Forge get_sigmas_beta(n, alpha=0.6, beta=0.6)
        vals = []
        for i in range(n):
            q = 1.0 - (i / float(n))
            ts = _beta_ppf(q, alpha=beta_alpha, beta=beta_beta)
            vals.append(_interp_sigma_table(table, ts * t_max))
        return vals + [0.0]

    if sch == "ays":
        # NVIDIA Align Your Steps (SDXL) log-linearly interpolated to arbitrary num_steps
        log_ays = [math.log(max(1e-6, v)) for v in AYS_SDXL_SIGMAS]
        m = len(log_ays) - 1
        vals = []
        for i in range(n):
            pos = (i / float(n - 1)) * m
            lo = int(math.floor(pos))
            hi = min(m, lo + 1)
            frac = pos - lo
            vals.append(math.exp(log_ays[lo] * (1.0 - frac) + log_ays[hi] * frac))
        return vals + [0.0]

    if sch == "sgm uniform":
        # Diffusers / Forge trailing spacing: t_i = (N - 1) - i * (N / n)
        step = len(table) / float(n)
        vals = [_interp_sigma_table(table, t_max - i * step) for i in range(n)]
        return vals + [0.0]

    if sch == "simple":
        # ComfyUI / Forge simple_scheduler: integer stride over ascending sigma table
        ss = len(table) / float(n)
        vals = [table[max(0, min(len(table) - 1, int(len(table) - 1 - int(i * ss))))] for i in range(n)]
        return vals + [0.0]

    if sch == "normal":
        # Explicit linspace from t=N-1 down to t=0
        vals = [_interp_sigma_table(table, t_max * (1.0 - i / float(n - 1))) for i in range(n)]
        return vals + [0.0]

    # Automatic: leading timestep spacing (matches Diffusers/Forge default leading)
    step = len(table) // n
    if step < 1:
        vals = [_interp_sigma_table(table, t_max * (1.0 - i / float(n - 1))) for i in range(n)]
    else:
        ts_leading = [min(len(table) - 1, i * step) for i in range(n)]
        vals = [table[t] for t in reversed(ts_leading)]
    return vals + [0.0]


def _extract_scheduler_full_sigmas(scheduler: Any) -> list[float]:
    """Read ascending full sigma table from a Diffusers scheduler's alphas_cumprod."""
    acp = getattr(scheduler, "alphas_cumprod", None)
    if acp is not None:
        try:
            vals = acp.detach().cpu().tolist() if hasattr(acp, "detach") else list(acp)
            if len(vals) >= 2:
                return [math.sqrt(max(1e-12, (1.0 - float(a)) / max(1e-12, float(a)))) for a in vals]
        except Exception:
            pass
    cfg = getattr(scheduler, "config", {}) or {}
    return _default_sdxl_full_sigmas(
        num_train_timesteps=int(cfg.get("num_train_timesteps", 1000)),
        beta_start=float(cfg.get("beta_start", 0.00085)),
        beta_end=float(cfg.get("beta_end", 0.012)),
    )


def _attach_custom_sigma_schedule(scheduler: Any, schedule_name: str, sampler_label: str) -> Any:
    """Wrap scheduler.set_timesteps so custom schedules (Polyexponential, Beta, AYS, Simple, etc.)
    work uniformly across every Diffusers sampler without silently dropping flags."""
    orig_set_timesteps = scheduler.set_timesteps

    def _custom_set_timesteps(
        num_inference_steps: Optional[int] = None,
        device: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        # Honor caller-provided explicit sigmas/timesteps untouched
        if num_inference_steps is None or kwargs.get("sigmas") is not None or kwargs.get("timesteps") is not None:
            return orig_set_timesteps(num_inference_steps, device=device, *args, **kwargs)

        full_sigmas = _extract_scheduler_full_sigmas(scheduler)
        custom_sigmas = compute_schedule_sigmas(schedule_name, int(num_inference_steps), full_sigmas)
        active_sigmas = custom_sigmas[:-1]

        # 1) Prefer Diffusers native set_timesteps(sigmas=...) when supported by the scheduler
        try:
            return orig_set_timesteps(num_inference_steps=None, device=device, sigmas=active_sigmas, **kwargs)
        except Exception:
            pass

        # 2) Fallback: run base set_timesteps then inject exact sigmas + matching timesteps
        res = orig_set_timesteps(num_inference_steps, device=device, *args, **kwargs)
        try:
            import torch

            if hasattr(scheduler, "sigmas") and hasattr(scheduler, "_sigma_to_t"):
                sig_t = torch.tensor(custom_sigmas, dtype=torch.float32, device=device)
                scheduler.sigmas = sig_t
                # Map each active sigma to its continuous timestep via ascending full_sigmas
                mapped_t: list[float] = []
                n_tbl = len(full_sigmas)
                for s in active_sigmas:
                    lo, hi = 0, n_tbl - 1
                    while lo + 1 < hi:
                        mid = (lo + hi) // 2
                        if full_sigmas[mid] < s:
                            lo = mid
                        else:
                            hi = mid
                    s0, s1 = full_sigmas[lo], full_sigmas[hi]
                    frac = 0.0 if s1 <= s0 else max(0.0, min(1.0, (s - s0) / (s1 - s0)))
                    mapped_t.append(lo + frac)
                scheduler.timesteps = torch.tensor(mapped_t, dtype=torch.float32, device=device)
                if hasattr(scheduler, "_step_index"):
                    scheduler._step_index = None
                if hasattr(scheduler, "_begin_index"):
                    scheduler._begin_index = None
                return res

            # Discrete-timestep schedulers (e.g. DDIMScheduler): map custom sigmas to nearest integer timesteps
            if hasattr(scheduler, "timesteps"):
                mapped_int: list[int] = []
                n_tbl = len(full_sigmas)
                for s in active_sigmas:
                    best_i = min(range(n_tbl), key=lambda idx: abs(full_sigmas[idx] - s))
                    mapped_int.append(best_i)
                scheduler.timesteps = torch.tensor(mapped_int, dtype=torch.long, device=device)
                print(
                    f"[native_worker] warning: Sampler '{sampler_label}' uses discrete timesteps; "
                    f"mapped '{schedule_name}' sigmas to nearest integer timesteps.",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as exc:
            print(
                f"[native_worker] warning: Custom schedule '{schedule_name}' could not be applied to "
                f"'{sampler_label}' ({exc}); using default timesteps.",
                file=sys.stderr,
                flush=True,
            )
        return res

    scheduler.set_timesteps = _custom_set_timesteps
    scheduler._plinth_schedule_name = schedule_name
    return scheduler


def _deterministic_face_sampler(sampler_name: str) -> str:
    """Map ancestral/stochastic samplers to a deterministic counterpart for Face Detailer."""
    s = (sampler_name or "Euler").strip().lower()
    if s in ("euler a", "euler_a", "euler ancestral"):
        return "Euler"
    if s in ("dpm++ 2m sde", "dpmpp_2m_sde", "dpm++ sde", "dpmpp_sde"):
        return "DPM++ 2M"
    return sampler_name or "Euler"


def _build_scheduler(pipe: Any, sampler_name: str, scheduler_name: str) -> Any:
    """Map A1111/Forge sampler + scheduler names to a configured diffusers scheduler with Forge parity."""
    from diffusers import (
        DDIMScheduler,
        DPMSolverMultistepScheduler,
        DPMSolverSinglestepScheduler,
        EulerAncestralDiscreteScheduler,
        EulerDiscreteScheduler,
        UniPCMultistepScheduler,
    )

    base_cfg = dict(pipe.scheduler.config)
    for stale in (
        "use_karras_sigmas",
        "use_exponential_sigmas",
        "use_beta_sigmas",
        "algorithm_type",
        "timestep_spacing",
        "solver_order",
    ):
        base_cfg.pop(stale, None)

    raw_sampler = (sampler_name or "Euler a").strip()
    raw_sched = (scheduler_name or "Automatic").strip()
    s = raw_sampler.lower()
    sch = raw_sched.lower()

    # Default to "leading" timestep_spacing for Automatic (A1111 / Forge noise schedule crispness)
    extra: dict[str, Any] = {"timestep_spacing": "leading"}
    custom_schedule: Optional[str] = None

    if sch == "automatic":
        extra["timestep_spacing"] = "leading"
    elif sch == "normal":
        extra["timestep_spacing"] = "linspace"
    elif sch == "sgm uniform":
        extra["timestep_spacing"] = "trailing"
    elif sch == "karras":
        extra["use_karras_sigmas"] = True
    elif sch == "exponential":
        extra["use_exponential_sigmas"] = True
    elif sch in ("polyexponential", "beta", "ays", "simple"):
        custom_schedule = sch
    else:
        print(
            f"[native_worker] warning: Unknown scheduler '{raw_sched}'; falling back to 'Automatic'.",
            file=sys.stderr,
            flush=True,
        )
        sch = "automatic"

    if s in ("euler a", "euler_a", "euler ancestral"):
        cls = EulerAncestralDiscreteScheduler
    elif s == "euler":
        cls = EulerDiscreteScheduler
    elif s in ("dpm++ 2m", "dpmpp_2m"):
        cls = DPMSolverMultistepScheduler
        extra["algorithm_type"] = "dpmsolver++"
        extra["solver_order"] = 2
    elif s in ("dpm++ 2m sde", "dpmpp_2m_sde"):
        cls = DPMSolverMultistepScheduler
        extra["algorithm_type"] = "sde-dpmsolver++"
        extra["solver_order"] = 2
    elif s in ("dpm++ sde", "dpmpp_sde"):
        cls = DPMSolverSinglestepScheduler
    elif s == "ddim":
        cls = DDIMScheduler
        if sch in ("karras", "exponential"):
            extra.pop("use_karras_sigmas", None)
            extra.pop("use_exponential_sigmas", None)
            custom_schedule = sch
            print(
                f"[native_worker] warning: DDIM does not support native '{raw_sched}' sigmas; "
                f"mapping '{raw_sched}' schedule to nearest DDIM timesteps.",
                file=sys.stderr,
                flush=True,
            )
    elif s == "unipc":
        cls = UniPCMultistepScheduler
    else:
        print(
            f"[native_worker] warning: Unknown sampler '{raw_sampler}'; falling back to 'Euler a'.",
            file=sys.stderr,
            flush=True,
        )
        cls = EulerAncestralDiscreteScheduler

    try:
        sched = cls.from_config(base_cfg, **extra)
    except Exception as exc:
        # Older diffusers builds may not accept sigma flags on some schedulers; attach custom schedule instead of silently dropping
        print(
            f"[native_worker] warning: Sampler '{raw_sampler}' rejected scheduler kwargs {list(extra.keys())} ({exc}); "
            f"retrying with clean config.",
            file=sys.stderr,
            flush=True,
        )
        fallback_extra = {
            k: v
            for k, v in extra.items()
            if k not in ("use_karras_sigmas", "use_exponential_sigmas", "use_beta_sigmas")
        }
        try:
            sched = cls.from_config(base_cfg, **fallback_extra)
        except Exception:
            sched = cls.from_config(base_cfg)
        if sch in ("karras", "exponential") and custom_schedule is None:
            custom_schedule = sch

    if custom_schedule is not None:
        sched = _attach_custom_sigma_schedule(sched, custom_schedule, raw_sampler)
    else:
        sched._plinth_schedule_name = sch
    return sched

def _strip_prefix(key: str, prefixes: tuple[str, ...]) -> str:
    for p in prefixes:
        if key.startswith(p):
            return key[len(p):]
    return key


def _apply_text_encoder_override(pipe: Any, te_path: str, role: str, device: Any, dtype: Any) -> bool:
    """Load an external standalone CLIP-L (te1) or CLIP-G (te2) safetensors file into the active pipeline."""
    from safetensors.torch import load_file

    target_te = pipe.text_encoder if role == "te1" else getattr(pipe, "text_encoder_2", None)
    if target_te is None:
        return False

    raw_sd = load_file(te_path, device="cpu")
    target_keys = set(target_te.state_dict().keys())
    remapped: dict[str, Any] = {}
    prefixes = (
        "conditioner.embedders.0.transformer.",
        "conditioner.embedders.1.model.",
        "cond_stage_model.transformer.",
        "text_encoder.",
        "text_encoder_2.",
        "transformer.",
        "model.",
    )
    for k, v in raw_sd.items():
        if k in target_keys:
            remapped[k] = v.to(dtype=dtype)
            continue
        stripped = _strip_prefix(k, prefixes)
        # Try the key as-is, then both text_model wrapper variants: add the prefix for a
        # wrapped target (transformers 4.x CLIP-L) and strip it for a flattened target
        # (transformers >= 5.6 CLIP-L, where text_model.* no longer exists).
        variants = [stripped]
        if stripped.startswith("text_model."):
            variants.append(stripped[len("text_model."):])
        else:
            variants.append(f"text_model.{stripped}")
        for cand in variants:
            if cand in target_keys:
                remapped[cand] = v.to(dtype=dtype)
                break

    if not remapped:
        print(
            f"[native_worker] WARNING: External TE ({role}) override {Path(te_path).name} matched 0 of "
            f"{len(target_keys)} target weights (file has {len(raw_sd)} tensors); override not applied.",
            file=sys.stderr,
            flush=True,
        )
        return False
    missing = len(target_keys - set(remapped))
    if missing:
        print(
            f"[native_worker] External TE ({role}) override {Path(te_path).name}: loaded "
            f"{len(remapped)}/{len(target_keys)} target weights ({missing} left from the checkpoint).",
            file=sys.stderr,
            flush=True,
        )
    target_te.load_state_dict(remapped, strict=False)
    target_te.to(device=device, dtype=dtype)
    return True


YUNET_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


def _get_yunet_model_path() -> Optional[Path]:
    """Locate (or lazily download) the lightweight ~230 KB OpenCV YuNet ONNX face detector."""
    env_path = os.environ.get("PLINTH_YUNET_MODEL_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        return p if p.is_file() else None

    ws_root = Path(os.environ.get("STUDIO_WORKSPACE_ROOT", "/workspace"))
    model_path = ws_root / "models" / "face_detection" / YUNET_MODEL_FILENAME
    if model_path.is_file() and model_path.stat().st_size > 10_000:
        return model_path

    if os.environ.get("PLINTH_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return None

    try:
        import urllib.request

        model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = model_path.with_name(f"{model_path.name}.{os.getpid()}.tmp")
        with urllib.request.urlopen(YUNET_MODEL_URL, timeout=10) as resp:
            data = resp.read()
        if len(data) > 10_000:
            tmp.write_bytes(data)
            tmp.replace(model_path)
            return model_path
        tmp.unlink(missing_ok=True)
    except Exception as exc:
        print(
            f"[native_worker] YuNet face detector download unavailable ({exc}); falling back to Haar cascade.",
            file=sys.stderr,
            flush=True,
        )
    return None


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _pad_face_box(
    x: int,
    y: int,
    fw: int,
    fh: int,
    img_w: int,
    img_h: int,
    padding: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Build (padded_crop_box, face_rect) keeping full padding when possible without squashing edge crops."""
    fx1 = max(0, min(img_w - 1, int(round(x))))
    fy1 = max(0, min(img_h - 1, int(round(y))))
    fx2 = max(fx1 + 1, min(img_w, int(round(x + fw))))
    fy2 = max(fy1 + 1, min(img_h, int(round(y + fh))))

    cx = (fx1 + fx2) / 2.0
    cy = (fy1 + fy2) / 2.0
    pad = max(0, int(padding))
    side = max(fx2 - fx1, fy2 - fy1) + pad * 2
    x1 = int(round(cx - side / 2.0))
    y1 = int(round(cy - side / 2.0))
    x2 = int(round(cx + side / 2.0))
    y2 = int(round(cy + side / 2.0))

    # Clamp to image bounds; downstream compute_aspect_preserving_crop_size handles non-square edge crops cleanly
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w, x2)
    y2 = min(img_h, y2)
    return (x1, y1, x2, y2), (fx1, fy1, fx2, fy2)


def _detect_faces_detailed(
    img: Image.Image,
    padding: int = 48,
    max_faces: int = 3,
) -> tuple[list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]], str]:
    """Detect faces with OpenCV YuNet (FaceDetectorYN) for frontal/profile/tilted faces,
    gracefully falling back to OpenCV Haar (frontal + profile cascades).

    Returns ([(crop_box, face_rect), ...], status_note).
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return [], "Face Detailer skipped: opencv-python not installed in worker environment."

    rgb = np.array(img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    raw_faces: list[tuple[int, int, int, int, float]] = []
    detector_used = ""

    # 1) Primary: OpenCV YuNet (handles profiles, tilted faces, small faces reliably)
    if hasattr(cv2, "FaceDetectorYN"):
        yunet_path = _get_yunet_model_path()
        if yunet_path is not None:
            try:
                det = cv2.FaceDetectorYN.create(
                    str(yunet_path),
                    "",
                    (img.width, img.height),
                    score_threshold=0.6,
                    nms_threshold=0.3,
                    top_k=5000,
                )
                _, dets = det.detect(bgr)
                detector_used = "YuNet"
                if dets is not None and len(dets) > 0:
                    for row in dets:
                        rx, ry, rw, rh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                        score = float(row[-1]) if len(row) > 4 else 1.0
                        if rw >= 24 and rh >= 24:
                            raw_faces.append((int(round(rx)), int(round(ry)), int(round(rw)), int(round(rh)), score))
            except Exception as exc:
                print(
                    f"[native_worker] YuNet detection error ({exc}); falling back to Haar cascade.",
                    file=sys.stderr,
                    flush=True,
                )
                detector_used = ""

    # 2) Graceful fallback: OpenCV Haar frontal + profile cascades with IoU NMS
    if not detector_used:
        detector_used = "Haar"
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        min_dim = max(32, min(img.width, img.height) // 16)
        cascades_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        frontal_path = os.path.join(cascades_dir, "haarcascade_frontalface_default.xml") if cascades_dir else ""
        profile_path = os.path.join(cascades_dir, "haarcascade_profileface.xml") if cascades_dir else ""
        if not frontal_path or not os.path.isfile(frontal_path):
            return [], "Face Detailer skipped: face detector model/cascade not found."

        frontal = cv2.CascadeClassifier(frontal_path)
        f_boxes = frontal.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_dim, min_dim))
        for (x, y, w, h) in f_boxes:
            raw_faces.append((int(x), int(y), int(w), int(h), 1.0))

        if profile_path and os.path.isfile(profile_path):
            prof = cv2.CascadeClassifier(profile_path)
            p_boxes = prof.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_dim, min_dim))
            for (x, y, w, h) in p_boxes:
                cand = (int(x), int(y), int(x + w), int(y + h))
                if all(_box_iou(cand, (fx, fy, fx + fw, fy + fh)) < 0.35 for fx, fy, fw, fh, _ in raw_faces):
                    raw_faces.append((int(x), int(y), int(w), int(h), 0.85))

    if not raw_faces:
        return [], f"Face Detailer: no faces detected ({detector_used})."

    # Sort largest faces first
    sorted_faces = sorted(raw_faces, key=lambda f: int(f[2]) * int(f[3]), reverse=True)[: max(1, int(max_faces))]
    entries: list[tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = []
    for (x, y, fw, fh, _score) in sorted_faces:
        crop_box, face_rect = _pad_face_box(x, y, fw, fh, img.width, img.height, padding)
        if crop_box[2] - crop_box[0] >= 32 and crop_box[3] - crop_box[1] >= 32:
            entries.append((crop_box, face_rect))

    return entries, f"Face Detailer refined {len(entries)} face(s) ({detector_used})."


def _detect_faces_boxes(img: Image.Image, padding: int = 48, max_faces: int = 3) -> tuple[list[tuple[int, int, int, int]], str]:
    """Detect face bounding boxes (YuNet primary, Haar fallback).

    Returns (boxes, status_note) where each box is (x1, y1, x2, y2) with padding applied.
    """
    entries, note = _detect_faces_detailed(img, padding=padding, max_faces=max_faces)
    return [crop_box for crop_box, _ in entries], note


def compute_tile_grid(
    width: int,
    height: int,
    tile_size: int = 512,
    tile_overlap: int = 64,
) -> list[tuple[int, int, int, int]]:
    """Compute overlapping (x0, y0, x1, y1) tile boxes covering width x height."""
    w = max(1, int(width))
    h = max(1, int(height))
    ts = max(64, int(tile_size))
    ov = max(0, min(int(tile_overlap), ts // 2 - 1 if ts >= 4 else 0))

    def _axis_starts(length: int) -> list[int]:
        if length <= ts:
            return [0]
        step = max(1, ts - ov)
        starts: list[int] = []
        pos = 0
        while pos + ts < length:
            starts.append(pos)
            pos += step
        last = max(0, length - ts)
        if not starts or starts[-1] != last:
            starts.append(last)
        return starts

    xs = _axis_starts(w)
    ys = _axis_starts(h)
    tiles: list[tuple[int, int, int, int]] = []
    for y0 in ys:
        y1 = min(h, y0 + ts)
        for x0 in xs:
            x1 = min(w, x0 + ts)
            tiles.append((x0, y0, x1, y1))
    return tiles


def make_feather_mask(
    width: int,
    height: int,
    *,
    fade_left: int = 0,
    fade_top: int = 0,
    fade_right: int = 0,
    fade_bottom: int = 0,
) -> Any:
    """Create a 2D raised-cosine feather mask in (0, 1] for seamless tile blending.

    Returns a float32 numpy ndarray when numpy is available, else a list of rows of floats.
    """
    import math

    fl = min(max(0, int(fade_left)), width // 2)
    fr = min(max(0, int(fade_right)), width // 2)
    ft = min(max(0, int(fade_top)), height // 2)
    fb = min(max(0, int(fade_bottom)), height // 2)

    try:
        import numpy as np

        wx = np.ones(width, dtype=np.float32)
        wy = np.ones(height, dtype=np.float32)

        def _ramp(n: int) -> Any:
            t = (np.arange(n, dtype=np.float32) + 0.5) / float(n)
            return 0.5 - 0.5 * np.cos(np.pi * t)

        if fl > 0:
            wx[:fl] *= _ramp(fl)
        if fr > 0:
            wx[width - fr :] *= _ramp(fr)[::-1]
        if ft > 0:
            wy[:ft] *= _ramp(ft)
        if fb > 0:
            wy[height - fb :] *= _ramp(fb)[::-1]

        return np.maximum(wy[:, None] * wx[None, :], 1e-4)
    except ImportError:
        wx_py = [1.0] * width
        wy_py = [1.0] * height

        def _ramp_py(n: int) -> list[float]:
            return [0.5 - 0.5 * math.cos(math.pi * ((i + 0.5) / float(n))) for i in range(n)]

        if fl > 0:
            r = _ramp_py(fl)
            for i in range(fl):
                wx_py[i] *= r[i]
        if fr > 0:
            r = _ramp_py(fr)[::-1]
            for i in range(fr):
                wx_py[width - fr + i] *= r[i]
        if ft > 0:
            r = _ramp_py(ft)
            for i in range(ft):
                wy_py[i] *= r[i]
        if fb > 0:
            r = _ramp_py(fb)[::-1]
            for i in range(fb):
                wy_py[height - fb + i] *= r[i]

        return [[max(wy_py[y] * wx_py[x], 1e-4) for x in range(width)] for y in range(height)]


_PONY_ANIME_CKPT_RE = re.compile(
    r"(pony|pdxl|anime|illustrious|noobai|hentai|waifu)",
    re.IGNORECASE,
)


def _detect_detail_checkpoint_warning(checkpoint_path: str) -> str:
    """Return a non-blocking warning if the detail checkpoint looks like a Pony/anime model."""
    stem = Path(checkpoint_path or "").stem
    if stem and _PONY_ANIME_CKPT_RE.search(stem):
        return (
            "The selected detail checkpoint looks like a Pony/anime model. "
            "For best photographic fidelity, choose a photorealistic SDXL checkpoint under Advanced."
        )
    return ""


def _srgb_to_lab_numpy(rgb_u8: Any) -> tuple[Any, Any, Any]:
    """Exact sRGB (uint8 HxWx3) -> CIE LAB (D65, float32 L, a, b) using numpy."""
    import numpy as np

    srgb = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, np.power((srgb + 0.055) / 1.055, 2.4))
    r, g, b = lin[:, :, 0], lin[:, :, 1], lin[:, :, 2]

    # sRGB -> CIE XYZ (D65 reference white: Xn=0.95047, Yn=1.00000, Zn=1.08883)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = np.float32(216.0 / 24389.0)  # 0.008856451679...
    kappa = np.float32(24389.0 / 27.0)  # 903.296296...

    def _f(t: Any) -> Any:
        t_pos = np.maximum(t, np.float32(0.0))
        return np.where(t_pos > eps, np.cbrt(t_pos), (kappa * t_pos + np.float32(16.0)) / np.float32(116.0))

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = np.float32(116.0) * fy - np.float32(16.0)
    a = np.float32(500.0) * (fx - fy)
    b_ch = np.float32(200.0) * (fy - fz)
    return L.astype(np.float32), a.astype(np.float32), b_ch.astype(np.float32)


def _lab_to_srgb_numpy(L: Any, a: Any, b_ch: Any) -> Any:
    """Exact CIE LAB (D65, float32 L, a, b) -> sRGB (uint8 HxWx3) using numpy."""
    import numpy as np

    fy = (L + np.float32(16.0)) / np.float32(116.0)
    fx = a / np.float32(500.0) + fy
    fz = fy - b_ch / np.float32(200.0)

    delta = np.float32(6.0 / 29.0)
    three_delta_sq = np.float32(3.0 * (6.0 / 29.0) ** 2)
    offset = np.float32(4.0 / 29.0)

    def _finv(t: Any) -> Any:
        return np.where(t > delta, t * t * t, three_delta_sq * (t - offset))

    x = _finv(fx) * np.float32(0.95047)
    y = _finv(fy) * np.float32(1.00000)
    z = _finv(fz) * np.float32(1.08883)

    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z

    lin = np.stack([r_lin, g_lin, b_lin], axis=-1)
    lin = np.clip(lin, np.float32(0.0), np.float32(1.0))
    srgb = np.where(
        lin <= np.float32(0.0031308),
        lin * np.float32(12.92),
        np.float32(1.055) * np.power(lin, np.float32(1.0 / 2.4)) - np.float32(0.055),
    )
    return np.clip(srgb * np.float32(255.0), np.float32(0.0), np.float32(255.0)).round().astype(np.uint8)


def _rgb_pixel_to_lab(r8: int, g8: int, b8: int) -> tuple[float, float, float]:
    """Pure-Python exact sRGB -> CIE LAB (D65) for a single pixel."""
    sr = r8 / 255.0
    sg = g8 / 255.0
    sb = b8 / 255.0
    r = sr / 12.92 if sr <= 0.04045 else ((sr + 0.055) / 1.055) ** 2.4
    g = sg / 12.92 if sg <= 0.04045 else ((sg + 0.055) / 1.055) ** 2.4
    b = sb / 12.92 if sb <= 0.04045 else ((sb + 0.055) / 1.055) ** 2.4

    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b)
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx = x ** (1.0 / 3.0) if x > eps else (kappa * x + 16.0) / 116.0
    fy = y ** (1.0 / 3.0) if y > eps else (kappa * y + 16.0) / 116.0
    fz = z ** (1.0 / 3.0) if z > eps else (kappa * z + 16.0) / 116.0
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _lab_pixel_to_rgb(L: float, a: float, b_ch: float) -> tuple[int, int, int]:
    """Pure-Python exact CIE LAB (D65) -> sRGB uint8 for a single pixel."""
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b_ch / 200.0

    delta = 6.0 / 29.0
    three_delta_sq = 3.0 * delta * delta
    offset = 4.0 / 29.0
    x = (fx * fx * fx if fx > delta else three_delta_sq * (fx - offset)) * 0.95047
    y = (fy * fy * fy if fy > delta else three_delta_sq * (fy - offset))
    z = (fz * fz * fz if fz > delta else three_delta_sq * (fz - offset)) * 1.08883

    r_lin = max(0.0, min(1.0, 3.2404542 * x - 1.5371385 * y - 0.4985314 * z))
    g_lin = max(0.0, min(1.0, -0.9692660 * x + 1.8760108 * y + 0.0415560 * z))
    b_lin = max(0.0, min(1.0, 0.0556434 * x - 0.2040259 * y + 1.0572252 * z))

    def _enc(v: float) -> int:
        s = v * 12.92 if v <= 0.0031308 else 1.055 * (v ** (1.0 / 2.4)) - 0.055
        return max(0, min(255, int(round(s * 255.0))))

    return (_enc(r_lin), _enc(g_lin), _enc(b_lin))


def _gaussian_kernel_1d(sigma: float) -> list[float]:
    import math

    s = max(0.5, float(sigma))
    radius = max(1, int(math.ceil(3.0 * s)))
    inv_2s2 = 1.0 / (2.0 * s * s)
    k = [math.exp(-(i * i) * inv_2s2) for i in range(-radius, radius + 1)]
    total = sum(k)
    return [v / total for v in k]


def _gaussian_blur_2d_numpy(arr: Any, sigma: float) -> Any:
    """Separable 2D float32 Gaussian blur with edge padding (zero extra dependencies)."""
    import numpy as np

    k = np.asarray(_gaussian_kernel_1d(sigma), dtype=np.float32)
    r = len(k) // 2
    h, w = arr.shape
    pad_x = np.pad(arr, ((0, 0), (r, r)), mode="edge")
    h_out = np.zeros((h, w), dtype=np.float32)
    for i, wv in enumerate(k):
        h_out += wv * pad_x[:, i : i + w]
    pad_y = np.pad(h_out, ((r, r), (0, 0)), mode="edge")
    v_out = np.zeros((h, w), dtype=np.float32)
    for i, wv in enumerate(k):
        v_out += wv * pad_y[i : i + h, :]
    return v_out


def _gaussian_blur_2d_py(vals: list[float], w: int, h: int, sigma: float) -> list[float]:
    """Pure-Python separable 2D float Gaussian blur with edge clamping."""
    k = _gaussian_kernel_1d(sigma)
    r = len(k) // 2
    tmp = [0.0] * (w * h)
    for y in range(h):
        row = y * w
        for x in range(w):
            acc = 0.0
            for i, wv in enumerate(k):
                sx = x + i - r
                if sx < 0:
                    sx = 0
                elif sx >= w:
                    sx = w - 1
                acc += wv * vals[row + sx]
            tmp[row + x] = acc
    out = [0.0] * (w * h)
    for y in range(h):
        for x in range(w):
            acc = 0.0
            for i, wv in enumerate(k):
                sy = y + i - r
                if sy < 0:
                    sy = 0
                elif sy >= h:
                    sy = h - 1
                acc += wv * tmp[sy * w + x]
            out[y * w + x] = acc
    return out


def apply_lab_highpass_detail(
    base_img: Image.Image,
    detail_img: Image.Image,
    detail_strength: float,
) -> Image.Image:
    """Hard fidelity lock: blend ONLY high-frequency luminance (CIE LAB L) from detail_img
    onto base_img, keeping base_img's color (a, b) and low/mid-frequency structure 100% locked.
    """
    base_rgb = base_img.convert("RGB")
    strength = max(0.0, min(0.6, float(detail_strength or 0.0)))
    if strength <= 0.0:
        return base_rgb

    det_rgb = detail_img.convert("RGB")
    if det_rgb.size != base_rgb.size:
        det_rgb = det_rgb.resize(base_rgb.size, Image.Resampling.LANCZOS)

    w, h = base_rgb.size
    # Scale high-pass cutoff sigma cleanly in [3.0, 5.0] px with output resolution
    sigma = max(3.0, min(5.0, round(max(w, h) / 512.0, 2)))
    # Smooth blend factor: 0.0 -> 0.0, 0.05 -> 0.14, 0.20 -> 0.57, 0.35+ -> 1.0
    blend = min(1.0, strength / 0.35)

    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[assignment]

    if np is not None:
        L_up, a_up, b_up = _srgb_to_lab_numpy(np.asarray(base_rgb, dtype=np.uint8))
        L_det, _, _ = _srgb_to_lab_numpy(np.asarray(det_rgb, dtype=np.uint8))
        L_det_blur = _gaussian_blur_2d_numpy(L_det, sigma)
        hf = L_det - L_det_blur
        L_out = np.clip(L_up + np.float32(blend) * hf, np.float32(0.0), np.float32(100.0))
        out_u8 = _lab_to_srgb_numpy(L_out, a_up, b_up)
        return Image.fromarray(out_u8, mode="RGB")

    # Pure-Python fallback (zero extra dependencies)
    n = w * h
    base_bytes = base_rgb.tobytes()
    det_bytes = det_rgb.tobytes()
    L_up_list = [0.0] * n
    a_up_list = [0.0] * n
    b_up_list = [0.0] * n
    L_det_list = [0.0] * n
    for i in range(n):
        b3 = i * 3
        lu, au, bu = _rgb_pixel_to_lab(base_bytes[b3], base_bytes[b3 + 1], base_bytes[b3 + 2])
        ld, _, _ = _rgb_pixel_to_lab(det_bytes[b3], det_bytes[b3 + 1], det_bytes[b3 + 2])
        L_up_list[i] = lu
        a_up_list[i] = au
        b_up_list[i] = bu
        L_det_list[i] = ld

    L_blur_list = _gaussian_blur_2d_py(L_det_list, w, h, sigma)

    out_bytes = bytearray(n * 3)
    for i in range(n):
        hf = L_det_list[i] - L_blur_list[i]
        L_out = max(0.0, min(100.0, L_up_list[i] + blend * hf))
        r8, g8, b8 = _lab_pixel_to_rgb(L_out, a_up_list[i], b_up_list[i])
        b3 = i * 3
        out_bytes[b3] = r8
        out_bytes[b3 + 1] = g8
        out_bytes[b3 + 2] = b8
    return Image.frombytes("RGB", (w, h), bytes(out_bytes))


def run_tiled_upscale(
    img: Image.Image,
    tile_fn: Any,
    *,
    tile_size: int = 512,
    tile_overlap: int = 64,
    progress_cb: Optional[Any] = None,
    cancel_check: Optional[Any] = None,
    pass_coords: bool = False,
    tile_batch_fn: Optional[Any] = None,
    batch_size: int = 1,
    stats: Optional[dict[str, Any]] = None,
) -> tuple[Image.Image, float]:
    """Run a per-tile (or same-size batched) upscaling callable with overlap and feathered seam blending.

    Preserves the exact same tile grid, overlap, and feathered blending whether batched or unbatched.
    Returns (blended_pil_image, detected_native_scale).
    """
    try:
        import numpy as np
    except ImportError:
        np = None  # type: ignore[assignment]

    rgb = img.convert("RGB")
    src_w, src_h = rgb.size
    tiles = compute_tile_grid(src_w, src_h, tile_size=tile_size, tile_overlap=tile_overlap)
    total = len(tiles)

    acc: Any = None
    wsum: Any = None
    native_scale = 1.0
    out_w = src_w
    out_h = src_h
    completed = 0

    def _blend_tile(out_tile: Image.Image, coords: tuple[int, int, int, int]) -> None:
        nonlocal acc, wsum, native_scale, out_w, out_h, completed
        x0, y0, x1, y1 = coords
        if not isinstance(out_tile, Image.Image):
            raise RuntimeError("Tile function must return a PIL Image.")
        out_tile = out_tile.convert("RGB")

        if acc is None:
            in_tw = max(1, x1 - x0)
            in_th = max(1, y1 - y0)
            scale_x = out_tile.width / float(in_tw)
            scale_y = out_tile.height / float(in_th)
            native_scale = (scale_x + scale_y) * 0.5
            out_w = max(1, int(round(src_w * scale_x)))
            out_h = max(1, int(round(src_h * scale_y)))
            if np is not None:
                acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
                wsum = np.zeros((out_h, out_w, 1), dtype=np.float32)
            else:
                acc = [0.0] * (out_h * out_w * 3)
                wsum = [0.0] * (out_h * out_w)

        ox0 = int(round(x0 * (out_w / float(src_w))))
        oy0 = int(round(y0 * (out_h / float(src_h))))
        ox1 = int(round(x1 * (out_w / float(src_w))))
        oy1 = int(round(y1 * (out_h / float(src_h))))
        expected_w = max(1, ox1 - ox0)
        expected_h = max(1, oy1 - oy0)
        if out_tile.size != (expected_w, expected_h):
            out_tile = out_tile.resize((expected_w, expected_h), Image.Resampling.LANCZOS)

        ov_out_x = int(round(tile_overlap * (out_w / float(src_w))))
        ov_out_y = int(round(tile_overlap * (out_h / float(src_h))))
        mask = make_feather_mask(
            expected_w,
            expected_h,
            fade_left=ov_out_x if x0 > 0 else 0,
            fade_top=ov_out_y if y0 > 0 else 0,
            fade_right=ov_out_x if x1 < src_w else 0,
            fade_bottom=ov_out_y if y1 < src_h else 0,
        )
        if np is not None:
            tile_arr = np.asarray(out_tile, dtype=np.float32)
            acc[oy0:oy1, ox0:ox1] += tile_arr * mask[:, :, None]
            wsum[oy0:oy1, ox0:ox1] += mask[:, :, None]
        else:
            raw_bytes = out_tile.tobytes()
            for ty in range(expected_h):
                m_row = mask[ty]
                dst_row = (oy0 + ty) * out_w + ox0
                src_row = ty * expected_w
                for tx in range(expected_w):
                    w = m_row[tx]
                    di = dst_row + tx
                    si = (src_row + tx) * 3
                    acc[di * 3] += raw_bytes[si] * w
                    acc[di * 3 + 1] += raw_bytes[si + 1] * w
                    acc[di * 3 + 2] += raw_bytes[si + 2] * w
                    wsum[di] += w

        completed += 1
        if progress_cb is not None:
            progress_cb(completed, total)

    eff_batch = max(1, int(batch_size)) if tile_batch_fn is not None else 1
    if stats is not None:
        stats.update(
            {
                "tiles": total,
                "tile_batch": eff_batch,
                "batched_calls": 0,
                "single_calls": 0,
                "max_chunk": 1,
                "oom_fallback": False,
            }
        )

    if eff_batch <= 1:
        for coords in tiles:
            if cancel_check is not None and cancel_check():
                raise GenerationCancelled("Upscaling cancelled by user.")
            x0, y0, x1, y1 = coords
            crop = rgb.crop((x0, y0, x1, y1))
            out_tile = tile_fn(crop, coords) if pass_coords else tile_fn(crop)
            if stats is not None:
                stats["single_calls"] += 1
            _blend_tile(out_tile, coords)
    else:
        # Group same-size tiles so every tensor batch has uniform (H, W) with zero padding artifacts.
        size_groups: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        for coords in tiles:
            sz = (coords[2] - coords[0], coords[3] - coords[1])
            size_groups.setdefault(sz, []).append(coords)

        for group_coords in size_groups.values():
            idx = 0
            while idx < len(group_coords):
                if cancel_check is not None and cancel_check():
                    raise GenerationCancelled("Upscaling cancelled by user.")
                cur_bs = max(1, eff_batch)
                chunk = group_coords[idx : idx + cur_bs]
                idx += len(chunk)
                crops = [rgb.crop(c) for c in chunk]
                if len(chunk) == 1:
                    out_tile = tile_fn(crops[0], chunk[0]) if pass_coords else tile_fn(crops[0])
                    if stats is not None:
                        stats["single_calls"] += 1
                    _blend_tile(out_tile, chunk[0])
                    continue
                try:
                    out_tiles = tile_batch_fn(crops, chunk) if pass_coords else tile_batch_fn(crops)
                    if not isinstance(out_tiles, (list, tuple)) or len(out_tiles) != len(chunk):
                        raise RuntimeError("Tile batch function must return one PIL Image per input tile.")
                except GenerationCancelled:
                    raise
                except Exception as exc:
                    if _is_cuda_oom(exc):
                        # OOM fallback: drop to batch size 1 and retry this chunk tile-by-tile
                        eff_batch = 1
                        if stats is not None:
                            stats["oom_fallback"] = True
                        NativeWorker._release_cuda_memory(full=True)
                        out_tiles = []
                        for crop, coords in zip(crops, chunk):
                            if cancel_check is not None and cancel_check():
                                raise GenerationCancelled("Upscaling cancelled by user.")
                            out_tiles.append(tile_fn(crop, coords) if pass_coords else tile_fn(crop))
                    else:
                        raise
                if stats is not None:
                    if len(chunk) > 1 and len(out_tiles) == len(chunk) and eff_batch > 1:
                        stats["batched_calls"] += 1
                        stats["max_chunk"] = max(int(stats["max_chunk"]), len(chunk))
                    else:
                        stats["single_calls"] += len(out_tiles)
                for out_tile, coords in zip(out_tiles, chunk):
                    _blend_tile(out_tile, coords)

    if stats is not None:
        stats["tile_batch_final"] = eff_batch

    if acc is None or wsum is None:
        return rgb, 1.0

    if np is not None:
        blended = np.clip(acc / np.maximum(wsum, 1e-6), 0.0, 255.0).round().astype(np.uint8)
        return Image.fromarray(blended, mode="RGB"), native_scale

    out_bytes = bytearray(out_h * out_w * 3)
    for i in range(out_h * out_w):
        inv = 1.0 / max(wsum[i], 1e-6)
        b3 = i * 3
        out_bytes[b3] = max(0, min(255, int(round(acc[b3] * inv))))
        out_bytes[b3 + 1] = max(0, min(255, int(round(acc[b3 + 1] * inv))))
        out_bytes[b3 + 2] = max(0, min(255, int(round(acc[b3 + 2] * inv))))
    return Image.frombytes("RGB", (out_w, out_h), bytes(out_bytes)), native_scale


def _find_upscaler_model_path(upscaler_name: str, upscaler_dirs: list[Path]) -> Optional[Path]:
    low = (upscaler_name or "").strip().lower()
    if not low:
        return None
    for d in upscaler_dirs:
        if not d.is_dir():
            continue
        for f in d.iterdir():
            if f.is_file() and f.suffix.lower() in (".pth", ".pt", ".safetensors", ".ckpt"):
                if f.stem.lower() == low or f.name.lower() == low:
                    return f
    return None


_SPANDREL_CACHE: dict[str, Any] = {"key": None, "model_desc": None}


def _spandrel_first_param(model_desc: Any) -> Any:
    try:
        inner = getattr(model_desc, "model", None) or model_desc
        params = getattr(inner, "parameters", None)
        if callable(params):
            for prm in params():
                return prm
    except Exception:
        pass
    return None


def _spandrel_param_device(model_desc: Any) -> str:
    prm = _spandrel_first_param(model_desc)
    return str(getattr(prm, "device", "")) if prm is not None else ""


def _spandrel_param_dtype(model_desc: Any) -> str:
    prm = _spandrel_first_param(model_desc)
    return str(getattr(prm, "dtype", "")).replace("torch.", "") if prm is not None else ""


def _ensure_spandrel_device_dtype(model_desc: Any, device: str, dtype: Any) -> None:
    """Put a cached spandrel model back on the expected device/dtype (and eval mode) before reuse."""
    prm = _spandrel_first_param(model_desc)
    try:
        if prm is not None:
            cur_dev = str(getattr(prm, "device", "")).split(":")[0]
            if cur_dev != str(device) or getattr(prm, "dtype", dtype) != dtype:
                model_desc.to(device=device, dtype=dtype)
        if hasattr(model_desc, "eval"):
            model_desc.eval()
        inner = getattr(model_desc, "model", None)
        if inner is not None and hasattr(inner, "eval"):
            inner.eval()
    except Exception as exc:
        print(f"[native_worker] Could not restore cached upscaler device/dtype: {exc}", file=sys.stderr, flush=True)


def evict_spandrel_cache() -> None:
    """Move any GPU-cached spandrel upscaler to CPU and release CUDA memory."""
    model_desc = _SPANDREL_CACHE.get("model_desc")
    _SPANDREL_CACHE["key"] = None
    _SPANDREL_CACHE["model_desc"] = None
    if model_desc is not None:
        try:
            inner = getattr(model_desc, "model", None)
            if inner is not None and hasattr(inner, "to"):
                try:
                    inner.to("cpu")
                except Exception:
                    pass
            if hasattr(model_desc, "to"):
                model_desc.to("cpu")
        except Exception:
            pass
        del model_desc
    NativeWorker._release_cuda_memory(full=True)


def _upscale_image(
    img: Image.Image,
    upscaler_name: str,
    target_w: int,
    target_h: int,
    upscaler_dirs: list[Path],
    *,
    tile_size: int = 512,
    tile_overlap: int = 64,
    progress_cb: Optional[Any] = None,
    cancel_check: Optional[Any] = None,
    tile_batch_size: Optional[int] = None,
    cache_model: Optional[bool] = None,
    stats: Optional[dict[str, Any]] = None,
) -> Image.Image:
    """Upscale a PIL image via tiled spandrel inference + feathered seam blending.

    Uses VRAM-gated same-size tile batching and (on 48GB+ GPUs) GPU model caching keyed by
    (path, mtime, dtype). Never silently falls back to Lanczos when a named upscaler is missing.
    """
    name = (upscaler_name or "Latent").strip()
    low = name.lower()
    if low in ("none", "lanczos", "latent", "latent (bicubic)", "latent (nearest)", ""):
        resample = Image.Resampling.BICUBIC if "bicubic" in low else Image.Resampling.LANCZOS
        if progress_cb is not None:
            progress_cb(1, 1)
        if stats is not None:
            stats.update(
                {
                    "device": "cpu",
                    "dtype": "lanczos",
                    "tile_batch": 1,
                    "model_cached": False,
                    "model_path": "",
                    "model_file": "",
                    "model_arch": "resample",
                }
            )
        return img.resize((target_w, target_h), resample)

    model_path = _find_upscaler_model_path(name, upscaler_dirs)
    if model_path is None:
        raise RuntimeError(
            f"Upscaler model '{name}' was not found in models/upscalers or models/ESRGAN. "
            "Install it on the Models tab or choose an installed upscaler."
        )

    model_desc: Any = None
    torch_mod: Any = None
    keep_cached = False
    _run_tile: Any = None
    _run_tile_batch: Any = None
    try:
        import numpy as np
        import spandrel
        import torch

        torch_mod = torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        free_vram, total_vram = _cuda_vram_info() if device == "cuda" else (0, 0)
        cache_hit = False
        want_cache = (
            bool(cache_model)
            if cache_model is not None
            else (device == "cuda" and should_cache_spandrel_upscaler(total_vram))
        )
        eff_batch = (
            max(1, int(tile_batch_size))
            if tile_batch_size is not None
            else recommended_spandrel_tile_batch(free_vram, total_vram, tile_size=tile_size)
        )

        st = model_path.stat()
        resolved_str = str(model_path.resolve())
        cuda_bf16 = device == "cuda" and bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())

        cached_key = _SPANDREL_CACHE.get("key")
        cached_model = _SPANDREL_CACHE.get("model_desc")
        if (
            want_cache
            and cached_model is not None
            and isinstance(cached_key, tuple)
            and len(cached_key) == 5
            and cached_key[:4] == (resolved_str, st.st_mtime_ns, st.st_size, device)
        ):
            model_desc = cached_model
            run_dtype = cached_key[4]
            keep_cached = True
            _ensure_spandrel_device_dtype(model_desc, device, run_dtype)
            cache_hit = True
        else:
            if cached_model is not None:
                evict_spandrel_cache()
            model_desc = spandrel.ModelLoader().load_from_file(str(model_path))
            use_bf16 = cuda_bf16 and bool(getattr(model_desc, "supports_bfloat16", False))
            run_dtype = torch.bfloat16 if use_bf16 else torch.float32
            model_desc.to(device=device, dtype=run_dtype).eval()
            if want_cache:
                _SPANDREL_CACHE["key"] = (resolved_str, st.st_mtime_ns, st.st_size, device, run_dtype)
                _SPANDREL_CACHE["model_desc"] = model_desc
                keep_cached = True

        def _run_tile(tile_pil: Image.Image) -> Image.Image:
            arr = np.asarray(tile_pil.convert("RGB"), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=run_dtype)
            out: Any = None
            try:
                with torch.inference_mode():
                    out = model_desc(tensor).float().clamp(0, 1)
                out_np = (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
                return Image.fromarray(out_np, mode="RGB")
            finally:
                del tensor, out

        def _run_tile_batch(tile_pils: list[Image.Image]) -> list[Image.Image]:
            if len(tile_pils) == 1:
                return [_run_tile(tile_pils[0])]
            arr = np.stack([np.asarray(t.convert("RGB"), dtype=np.float32) / 255.0 for t in tile_pils], axis=0)
            tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device, dtype=run_dtype)
            out: Any = None
            try:
                with torch.inference_mode():
                    out = model_desc(tensor).float().clamp(0, 1)
                out_np = (out.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
                return [Image.fromarray(out_np[i], mode="RGB") for i in range(out_np.shape[0])]
            finally:
                del tensor, out

        tile_stats: dict[str, Any] = {}
        up_img, _native_scale = run_tiled_upscale(
            img,
            _run_tile,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            tile_batch_fn=_run_tile_batch if eff_batch > 1 else None,
            batch_size=eff_batch,
            stats=tile_stats,
        )
        if stats is not None:
            stats.update(tile_stats)
            stats.update(
                {
                    "device": device,
                    "dtype": str(run_dtype).replace("torch.", ""),
                    "model_device": _spandrel_param_device(model_desc),
                    "model_dtype": _spandrel_param_dtype(model_desc),
                    "model_cached": bool(keep_cached),
                    "cache_hit": bool(cache_hit),
                    "free_vram_gb": round(free_vram / (1024 ** 3), 2),
                    "total_vram_gb": round(total_vram / (1024 ** 3), 2),
                    # Exact file that produced this result, so model switches are verifiable.
                    "model_path": resolved_str,
                    "model_file": model_path.name,
                    "model_arch": str(
                        getattr(model_desc, "architecture", None)
                        and getattr(model_desc.architecture, "name", "")
                        or type(getattr(model_desc, "model", model_desc)).__name__
                    ),
                }
            )
        if up_img.size != (target_w, target_h):
            up_img = up_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        return up_img
    except GenerationCancelled:
        raise
    except Exception as exc:
        if _is_cuda_oom(exc):
            keep_cached = False
            evict_spandrel_cache()
        raise RuntimeError(f"Upscaler '{name}' failed: {exc}") from exc
    finally:
        _run_tile = None
        _run_tile_batch = None
        if not keep_cached:
            try:
                if model_desc is not None:
                    inner = getattr(model_desc, "model", None)
                    if inner is not None and hasattr(inner, "to"):
                        try:
                            inner.to("cpu")
                        except Exception:
                            pass
                    if hasattr(model_desc, "to"):
                        model_desc.to("cpu")
            except Exception:
                pass
            model_desc = None
            gc.collect()
            gc.collect()
            if torch_mod is not None and torch_mod.cuda.is_available():
                try:
                    torch_mod.cuda.synchronize()
                except Exception:
                    pass
                try:
                    torch_mod.cuda.empty_cache()
                except Exception:
                    pass
                try:
                    torch_mod.cuda.ipc_collect()
                except Exception:
                    pass


class NativeWorker:
    def __init__(self, cancel_flag_path: str) -> None:
        self.cancel_flag_path = cancel_flag_path
        self.pipe: Any = None
        self.img2img_pipe: Any = None
        self.arch: str = "sdxl"
        self.loaded_checkpoint: Optional[str] = None
        self.loaded_vae: Optional[str] = None
        self.loaded_modules: list[str] = []
        self.loaded_loras: dict[str, str] = {}  # adapter_name -> file path
        self.loaded_lora_stamps: dict[str, str] = {}  # adapter_name -> "mtime_ns:size" of the loaded file
        self.lora_warnings: list[str] = []  # LoRAs requested but not loaded (missing/unresolved path)
        self._steering_pooled_cache: dict[str, list[float]] = {}
        self.active_lora_signature: str = ""
        self.loras_fused: bool = False
        self._uncompiled_unet: Any = None
        self.unet_compiled: bool = False
        # Sticky for the life of this process: torch.compile leaves Inductor/Triton/CUDA state that
        # in-process teardown cannot fully release, so the engine recycles the process instead.
        self.compile_used_ever: bool = False
        self.loaded_embeddings: dict[str, str] = {}  # trigger.lower() -> file stamp
        self.compel_cache_key: Optional[str] = None
        self.compel_instance: Any = None

    def _is_cancelled(self) -> bool:
        return bool(self.cancel_flag_path and os.path.exists(self.cancel_flag_path))

    def _clear_cancel(self) -> None:
        try:
            if self.cancel_flag_path and os.path.exists(self.cancel_flag_path):
                os.remove(self.cancel_flag_path)
        except OSError:
            pass

    @staticmethod
    def _release_cuda_memory(full: bool = False) -> None:
        if full:
            gc.collect()
            gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                if full:
                    torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if full:
                    torch.cuda.ipc_collect()
        except Exception:
            pass

    def _restore_vae_dtype(self) -> None:
        """Ensure an interrupted/OOM force_upcast decode never leaves the VAE stuck in fp32."""
        if self.pipe is None:
            return
        vae = getattr(self.pipe, "vae", None)
        if vae is None:
            return
        try:
            import torch

            vae_cfg = getattr(vae, "config", None)
            if getattr(vae_cfg, "force_upcast", False) and getattr(vae, "dtype", None) == torch.float32:
                vae.to(dtype=torch.float16)
        except Exception:
            pass

    def _unfuse_loras_if_needed(self) -> None:
        if not self.loras_fused or self.pipe is None:
            self.loras_fused = False
            return
        try:
            if hasattr(self.pipe, "unfuse_lora"):
                self.pipe.unfuse_lora()
        except Exception as exc:
            print(f"[native_worker] LoRA unfuse_lora warning: {exc}", file=sys.stderr, flush=True)
        self.loras_fused = False

    @staticmethod
    def _reset_torch_dynamo() -> None:
        try:
            import torch

            dynamo = getattr(torch, "_dynamo", None)
            if dynamo is not None and hasattr(dynamo, "reset"):
                dynamo.reset()
        except Exception:
            pass

    @staticmethod
    def _unwrap_compiled_module(mod: Any) -> Any:
        """Return the eager nn.Module underneath a torch.compile OptimizedModule wrapper (if any)."""
        seen: set[int] = set()
        while mod is not None and id(mod) not in seen and hasattr(mod, "_orig_mod"):
            seen.add(id(mod))
            inner = getattr(mod, "_orig_mod", None)
            if inner is None or inner is mod:
                break
            mod = inner
        return mod

    def _compiled_wrapper_present(self) -> bool:
        for p in (self.pipe, self.img2img_pipe):
            unet = getattr(p, "unet", None) if p is not None else None
            if unet is not None and hasattr(unet, "_orig_mod"):
                return True
        return False

    def _eager_unet(self) -> Any:
        """Best available eager UNet: the saved reference, else unwrap whatever the pipelines hold."""
        eager = self._uncompiled_unet
        if eager is None and self.pipe is not None:
            eager = getattr(self.pipe, "unet", None)
        if eager is None and self.img2img_pipe is not None:
            eager = getattr(self.img2img_pipe, "unet", None)
        return self._unwrap_compiled_module(eager)

    def _restore_eager_unet(self) -> bool:
        """Put the eager UNet back on both pipelines and drop every compiled reference.

        Returns True if this worker had a compiled UNet (flag or wrapper) before the restore.
        """
        was_compiled = bool(self.unet_compiled or self._uncompiled_unet is not None or self._compiled_wrapper_present())
        eager = self._eager_unet()
        if eager is not None:
            for p in (self.pipe, self.img2img_pipe):
                if p is None:
                    continue
                try:
                    if getattr(p, "unet", None) is not eager:
                        p.unet = eager
                except Exception as exc:
                    print(f"[native_worker] Could not restore eager UNet: {exc}", file=sys.stderr, flush=True)
        self._uncompiled_unet = None
        self.unet_compiled = False
        if was_compiled:
            self._reset_torch_dynamo()
            self._release_cuda_memory(full=True)
        return was_compiled

    def _sync_torch_compile(self, enable: bool) -> None:
        """Opt-in torch.compile(pipe.unet, mode='default', dynamic=True) on CUDA with clean reset.

        Uses mode='default' with dynamic=True (no CUDA graphs) and keeps img2img_pipe.unet eager so
        shape changes across Hires Fix, Face Detailer, and multi-image batches never stall, deadlock,
        or trigger repeated 30-60s CUDA-graph recaptures.
        """
        if self.pipe is None:
            return
        want = bool(enable)
        if not want:
            if self.unet_compiled or self._uncompiled_unet is not None or self._compiled_wrapper_present():
                self._restore_eager_unet()
            return
        if self.unet_compiled:
            return
        try:
            import torch

            if not torch.cuda.is_available() or not hasattr(torch, "compile"):
                return
            unet = self._unwrap_compiled_module(getattr(self.pipe, "unet", None))
            if unet is None:
                return
            emit(
                {
                    "type": "progress",
                    "phase": "loading",
                    "current_step": 0,
                    "total_steps": 1,
                    "percent": 4.0,
                    "message": "Compiling UNet with torch.compile (first-run warmup)…",
                }
            )
            self._uncompiled_unet = unet
            compiled = torch.compile(unet, mode="default", dynamic=True)
            self.pipe.unet = compiled
            # Keep img2img_pipe on eager UNet so Hires Fix / Face Detailer resolution changes
            # never trigger extra 30-60s recompilations.
            if self.img2img_pipe is not None:
                self.img2img_pipe.unet = unet
            self.unet_compiled = True
            self.compile_used_ever = True
        except Exception as exc:
            # Never leave a half-installed compiled wrapper behind with the flag cleared.
            eager = self._uncompiled_unet
            if eager is not None:
                try:
                    self.pipe.unet = eager
                    if self.img2img_pipe is not None:
                        self.img2img_pipe.unet = eager
                except Exception:
                    pass
            self._uncompiled_unet = None
            self.unet_compiled = False
            print(f"[native_worker] torch.compile skipped (using eager UNet): {exc}", file=sys.stderr, flush=True)

    def _install_vae_oom_guard(self, vae: Any) -> None:
        """Wrap VAE encode/decode so a CUDA OOM at high resolution retries with tiled VAE.

        Normal path is untouched (identical pixels). Only when the untiled FP32 VAE runs out of
        memory (e.g. 1664x2304 Hires Fix) does it release the cache and retry that single
        encode/decode with diffusers VAE tiling, then restore the previous tiling state.
        Batch slicing (lossless, one image at a time) is enabled separately via enable_slicing().
        """
        if vae is None or getattr(vae, "_plinth_oom_guard", False):
            return
        worker = self

        def _wrap(orig: Any, kind: str) -> Any:
            def guarded(x: Any, *args: Any, **kwargs: Any) -> Any:
                try:
                    return orig(x, *args, **kwargs)
                except Exception as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    if getattr(vae, "use_tiling", False):
                        raise
                print(
                    f"[native_worker] CUDA OOM during VAE {kind}; retrying with tiled VAE.",
                    file=sys.stderr,
                    flush=True,
                )
                worker._release_cuda_memory(full=True)
                prev_tiling = bool(getattr(vae, "use_tiling", False))
                try:
                    vae.enable_tiling()
                    return orig(x, *args, **kwargs)
                finally:
                    try:
                        if not prev_tiling:
                            vae.disable_tiling()
                    except Exception:
                        pass

            return guarded

        try:
            if callable(getattr(vae, "decode", None)):
                vae.decode = _wrap(vae.decode, "decode")
            if callable(getattr(vae, "encode", None)):
                vae.encode = _wrap(vae.encode, "encode")
            vae._plinth_oom_guard = True
        except Exception as exc:
            print(f"[native_worker] VAE OOM guard not installed: {exc}", file=sys.stderr, flush=True)

    def _unload(self) -> None:
        # Restore the eager UNet (unwrapping any compiled wrapper) BEFORE unfusing LoRAs or
        # detaching adapters, so fuse/unfuse/delete never operate on a compiled wrapper.
        self._restore_eager_unet()
        self._unfuse_loras_if_needed()

        # Explicitly detach any loaded LoRA / PEFT adapters before dropping pipeline refs
        if self.pipe is not None:
            if self.loaded_loras:
                try:
                    if hasattr(self.pipe, "delete_adapters"):
                        self.pipe.delete_adapters(list(self.loaded_loras.keys()))
                except Exception:
                    pass
            try:
                if hasattr(self.pipe, "unload_lora_weights"):
                    self.pipe.unload_lora_weights()
            except Exception:
                pass
        self.loaded_loras = {}
        self.loaded_lora_stamps = {}
        self.active_lora_signature = ""

        self.loaded_embeddings = {}
        # Break compel references BEFORE moving/tearing down the pipeline
        self.compel_instance = None
        self.compel_cache_key = ""

        old_pipe = self.pipe
        old_img2img = self.img2img_pipe
        self.img2img_pipe = None
        self.pipe = None

        # Vacate VRAM immediately by moving the shared pipeline components to CPU
        if old_pipe is not None:
            try:
                old_pipe.to("cpu")
            except Exception:
                pass

        # Break reference cycles across pipeline component attributes (Diffusers .components returns a fresh dict)
        component_attrs = (
            "unet",
            "vae",
            "text_encoder",
            "text_encoder_2",
            "tokenizer",
            "tokenizer_2",
            "scheduler",
            "feature_extractor",
            "safety_checker",
            "image_encoder",
        )
        for p in (old_img2img, old_pipe):
            if p is None:
                continue
            for attr in component_attrs:
                if hasattr(p, attr):
                    try:
                        setattr(p, attr, None)
                    except Exception:
                        pass

        del old_img2img, old_pipe
        self.loaded_checkpoint = None
        self.loaded_vae = None
        self.loaded_modules = []
        self.loras_fused = False
        evict_spandrel_cache()
        self._release_cuda_memory(full=True)

    def _ensure_loaded(
        self,
        checkpoint_path: str,
        vae_path: Optional[str] = None,
        module_paths: Optional[list[str]] = None,
    ) -> None:
        norm_ckpt = str(Path(checkpoint_path).resolve())
        norm_vae = str(Path(vae_path).resolve()) if vae_path else None
        norm_mods = sorted(str(Path(m).resolve()) for m in (module_paths or []) if m)

        if (
            self.pipe is not None
            and self.loaded_checkpoint == norm_ckpt
            and self.loaded_vae == norm_vae
            and self.loaded_modules == norm_mods
        ):
            return

        import torch
        from diffusers import (
            AutoencoderKL,
            StableDiffusionImg2ImgPipeline,
            StableDiffusionPipeline,
            StableDiffusionXLImg2ImgPipeline,
            StableDiffusionXLPipeline,
        )

        self._unload()
        arch = _detect_checkpoint_arch(norm_ckpt)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        emit({"type": "progress", "phase": "loading", "current_step": 0, "total_steps": 1, "percent": 5, "message": f"Loading {Path(norm_ckpt).name}…"})

        pipe: Any = None
        img2img_pipe: Any = None
        try:
            pipe_cls = StableDiffusionXLPipeline if arch == "sdxl" else StableDiffusionPipeline
            pipe = pipe_cls.from_single_file(
                norm_ckpt,
                torch_dtype=dtype,
                use_safetensors=norm_ckpt.lower().endswith(".safetensors"),
            )

            # Apply external VAE or Text Encoder overrides
            vae_override_path = norm_vae
            te_overrides: list[tuple[str, str]] = []
            for mp in norm_mods:
                try:
                    from app.services.safetensors_io import detect_module_role

                    role_info = detect_module_role(Path(mp))
                    role = role_info.get("role", "unknown")
                except Exception:
                    role = "vae" if "vae" in Path(mp).name.lower() else "unknown"
                if role == "vae" and not vae_override_path:
                    vae_override_path = mp
                elif role in ("te1", "te2"):
                    te_overrides.append((mp, role))

            if vae_override_path and Path(vae_override_path).is_file():
                try:
                    vae = AutoencoderKL.from_single_file(vae_override_path, torch_dtype=dtype)
                    pipe.vae = vae
                    del vae
                except Exception as exc:
                    print(f"[native_worker] External VAE load warning: {exc}", file=sys.stderr)

            total_vram_bytes = 0
            if device == "cuda":
                try:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                except Exception:
                    pass
                try:
                    total_vram_bytes = int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)
                except Exception:
                    total_vram_bytes = 0

            pipe.to(device)
            if device == "cuda":
                # channels_last only on the UNet. Never on the VAE: SDXL VAE decode/encode is
                # upcast to FP32 on >=16 GB GPUs, and changing the VAE memory layout is not worth
                # the risk for a micro-optimization.
                _unet = getattr(pipe, "unet", None)
                if _unet is not None and hasattr(_unet, "to"):
                    try:
                        _unet.to(memory_format=torch.channels_last)
                    except Exception:
                        pass
            vae_mod = getattr(pipe, "vae", None)
            if vae_mod is not None:
                # Always restore the VAE to contiguous NCHW (matches pre-speedup behavior).
                try:
                    vae_mod.to(memory_format=torch.contiguous_format)
                except Exception:
                    pass
                # VAE slicing is lossless (decodes a batch one image at a time) -> always on.
                if hasattr(vae_mod, "enable_slicing"):
                    vae_mod.enable_slicing()
            if should_enable_vae_tiling(total_vram_bytes):
                if hasattr(pipe, "enable_vae_tiling"):
                    pipe.enable_vae_tiling()
            else:
                if hasattr(pipe, "disable_vae_tiling"):
                    pipe.disable_vae_tiling()
            self._install_vae_oom_guard(vae_mod)

            if should_upcast_vae(total_vram_bytes, arch):
                vae_cfg = getattr(getattr(pipe, "vae", None), "config", None)
                if vae_cfg is not None and hasattr(vae_cfg, "force_upcast"):
                    vae_cfg.force_upcast = True

            for te_path, role in te_overrides:
                try:
                    if not _apply_text_encoder_override(pipe, te_path, role, device, dtype):
                        print(
                            f"[native_worker] WARNING: External TE ({role}) override {Path(te_path).name} "
                            "was not applied; generation uses the checkpoint text encoder.",
                            file=sys.stderr,
                            flush=True,
                        )
                except Exception as exc:
                    print(f"[native_worker] External TE ({role}) load warning: {exc}", file=sys.stderr)

            # Share components cleanly with img2img pipeline (zero extra VRAM!)
            img2img_cls = StableDiffusionXLImg2ImgPipeline if arch == "sdxl" else StableDiffusionImg2ImgPipeline
            img2img_pipe = img2img_cls(**pipe.components)

            self.pipe = pipe
            self.img2img_pipe = img2img_pipe
            self.arch = arch
            self.loaded_checkpoint = norm_ckpt
            self.loaded_vae = norm_vae
            self.loaded_modules = norm_mods
            self.loaded_loras = {}
            self.loaded_lora_stamps = {}
            self.active_lora_signature = ""
            self.loaded_embeddings = {}
            self.compel_cache_key = ""
            self.compel_instance = None
            del pipe, img2img_pipe
        except Exception:
            if pipe is not None:
                try:
                    pipe.to("cpu")
                except Exception:
                    pass
            del pipe, img2img_pipe
            self._unload()
            raise

    def _sync_loras(self, loras: list[dict[str, Any]], *, keep_compiled: Optional[bool] = None) -> None:
        """Hot-swap LoRA adapters on the pinned pipeline without reloading the base checkpoint.

        keep_compiled: when False, a compiled UNet is restored to eager and NOT recompiled afterwards
        (the request turned torch.compile off). None keeps the previous compiled/eager state.
        """
        # Each tuple: (adapter_name, resolved_path, unet_weight, te_weight, file_stamp)
        resolved: list[tuple[str, str, float, float, str]] = []
        self.lora_warnings = []
        for idx, item in enumerate(loras or []):
            fpath = str(item.get("path") or "").strip()
            label = str(item.get("name") or "").strip() or fpath or f"#{idx}"
            if not fpath or not os.path.isfile(fpath):
                warn = (
                    f"LoRA '{label}' was NOT loaded: "
                    + (f"file not found at {fpath}" if fpath else "its file could not be found on the pod")
                    + ". Check the LoRA name/path in Generate."
                )
                print(f"[native_worker] WARNING: {warn}", file=sys.stderr, flush=True)
                self.lora_warnings.append(warn)
                emit({
                    "type": "progress",
                    "phase": "lora",
                    "current_step": 0,
                    "total_steps": 0,
                    "percent": 1.0,
                    "message": "WARNING: " + warn,
                })
                continue
            adapter_name = f"lora_{idx}_{Path(fpath).stem[:24]}".replace(".", "_").replace("-", "_")
            unet_weight = float(item.get("weight", 1.0))
            te_raw = item.get("te_weight")
            te_weight = float(te_raw) if te_raw is not None else unet_weight
            resolved_path = str(Path(fpath).resolve())
            # Include mtime + size so a LoRA file re-written in place (e.g. re-trained epoch
            # with the same filename) changes the signature and is reloaded instead of
            # keeping the stale adapter weights.
            resolved.append((adapter_name, resolved_path, unet_weight, te_weight, _lora_file_stamp(resolved_path)))

        sig = json.dumps(resolved)
        if sig == self.active_lora_signature:
            return

        # Mutate LoRA adapters on the uncompiled base UNet so fuse/unfuse never touches a compiled wrapper
        was_compiled = bool(self.unet_compiled or self._compiled_wrapper_present())
        if was_compiled or self._uncompiled_unet is not None:
            self._restore_eager_unet()
        recompile_after = was_compiled and keep_compiled is not False

        # Always unfuse previously fused LoRAs before changing weights, swapping adapters, or clearing
        self._unfuse_loras_if_needed()

        def _clear_active_loras() -> None:
            if not self.loaded_loras:
                return
            try:
                if hasattr(self.pipe, "delete_adapters"):
                    self.pipe.delete_adapters(list(self.loaded_loras.keys()))
            except Exception:
                pass
            try:
                self.pipe.unload_lora_weights()
            except Exception:
                pass
            self.loaded_loras = {}
            self.loaded_lora_stamps = {}
            self._release_cuda_memory(full=True)

        if not resolved:
            _clear_active_loras()
            self.active_lora_signature = sig
            if recompile_after:
                self._sync_torch_compile(True)
            return

        # Check if same files are already loaded and only weights changed (instant set_adapters!)
        desired_paths = {a: p for a, p, _, _, _ in resolved}
        desired_stamps = {a: st for a, _, _, _, st in resolved}
        if desired_paths != self.loaded_loras or desired_stamps != self.loaded_lora_stamps:
            _clear_active_loras()
            for adapter_name, fpath, _, _, stamp in resolved:
                self.pipe.load_lora_weights(
                    str(Path(fpath).parent),
                    weight_name=Path(fpath).name,
                    adapter_name=adapter_name,
                )
                self.loaded_loras[adapter_name] = fpath
                self.loaded_lora_stamps[adapter_name] = stamp
            self._release_cuda_memory(full=False)

        names = [a for a, _, _, _, _ in resolved]
        unet_weights = [uw for _, _, uw, _, _ in resolved]
        te_weights = [tw for _, _, _, tw, _ in resolved]
        has_split = any(abs(uw - tw) > 1e-6 for uw, tw in zip(unet_weights, te_weights))
        te_components = [c for c in ("text_encoder", "text_encoder_2") if getattr(self.pipe, c, None) is not None]

        def _apply_component_te_weights() -> None:
            set_w_fn = None
            try:
                from diffusers.utils import set_weights_and_activate_adapters as set_w_fn  # type: ignore
            except Exception:
                set_w_fn = None
            for comp_name in te_components:
                comp = getattr(self.pipe, comp_name, None)
                if comp is None:
                    continue
                if hasattr(comp, "set_adapters"):
                    try:
                        comp.set_adapters(names, te_weights)
                        continue
                    except Exception:
                        pass
                if set_w_fn is not None:
                    try:
                        set_w_fn(comp, names, te_weights)
                    except Exception:
                        pass

        if not has_split:
            self.pipe.set_adapters(names, adapter_weights=unet_weights)
            if hasattr(self.pipe, "fuse_lora"):
                try:
                    self.pipe.fuse_lora()
                    self.loras_fused = True
                except Exception as exc:
                    self.loras_fused = False
                    print(
                        f"[native_worker] LoRA fuse_lora unavailable (falling back to unfused adapters): {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
        else:
            # Split UNet / Text Encoder weights (<lora:name:unet_w:te_w>)
            fused_split = False
            if hasattr(self.pipe, "fuse_lora"):
                try:
                    self.pipe.set_adapters(names, adapter_weights=unet_weights)
                    self.pipe.fuse_lora(components=["unet"])
                    if te_components:
                        self.pipe.set_adapters(names, adapter_weights=te_weights)
                        self.pipe.fuse_lora(components=te_components)
                    self.loras_fused = True
                    fused_split = True
                except TypeError:
                    # Fallback if fuse_lora does not accept components=...
                    self._unfuse_loras_if_needed()
                except Exception as exc:
                    self._unfuse_loras_if_needed()
                    print(
                        f"[native_worker] Split LoRA fuse_lora fallback ({exc}); applying per-component adapters.",
                        file=sys.stderr,
                        flush=True,
                    )

            if not fused_split:
                self.pipe.set_adapters(names, adapter_weights=unet_weights)
                _apply_component_te_weights()
                if hasattr(self.pipe, "fuse_lora"):
                    try:
                        self.pipe.fuse_lora()
                        self.loras_fused = True
                    except Exception as exc:
                        self.loras_fused = False
                        print(
                            f"[native_worker] LoRA fuse_lora unavailable (using unfused split adapters): {exc}",
                            file=sys.stderr,
                            flush=True,
                        )

        self.active_lora_signature = sig
        if recompile_after:
            self._sync_torch_compile(True)
        for _adapter_name, fpath, unet_w, te_w, _stamp in resolved:
            w_desc = f"unet={unet_w}, te={te_w}" if abs(unet_w - te_w) > 1e-6 else f"weight={unet_w}"
            print(
                f"[native_worker] Loaded LoRA: {Path(fpath).stem} ({w_desc}) from {fpath}",
                file=sys.stderr,
                flush=True,
            )

    def _resolve_embeddings_dirs(self, embeddings_dirs: Optional[list[Any]] = None) -> list[Path]:
        if embeddings_dirs:
            return [Path(str(d)) for d in embeddings_dirs if d]
        ws_root = Path(os.environ.get("STUDIO_WORKSPACE_ROOT", "/workspace"))
        return [ws_root / "models" / "embeddings"]

    def _load_textual_inversion_embeddings(
        self,
        prompt: str,
        negative_prompt: str,
        embeddings_dirs: Optional[list[Any]] = None,
    ) -> tuple[str, str]:
        """Load matching Textual-Inversion embeddings (.safetensors/.pt/.bin) from Plinth's embeddings folder.

        Safe no-op when no embeddings exist or none match the prompt/negative prompt.
        """
        if self.pipe is None or not hasattr(self.pipe, "load_textual_inversion"):
            return prompt, negative_prompt
        combined = f"{prompt or ''} {negative_prompt or ''}"
        if not combined.strip():
            return prompt, negative_prompt

        dirs = self._resolve_embeddings_dirs(embeddings_dirs)
        candidates: list[Path] = []
        for d in dirs:
            if d.is_dir():
                for f in sorted(d.iterdir()):
                    if f.is_file() and f.suffix.lower() in (".safetensors", ".pt", ".bin"):
                        candidates.append(f)
        if not candidates:
            return prompt, negative_prompt

        pos_out = str(prompt or "")
        neg_out = str(negative_prompt or "")

        for fpath in candidates:
            trigger = fpath.stem
            if not trigger:
                continue
            pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(trigger) + r"(?![A-Za-z0-9_])", re.IGNORECASE)
            if not pat.search(combined):
                continue

            # Normalize case in prompts to the canonical trigger token registered on the tokenizer
            pos_out = pat.sub(trigger, pos_out)
            neg_out = pat.sub(trigger, neg_out)

            key = trigger.lower()
            stamp = _lora_file_stamp(str(fpath))
            if self.loaded_embeddings.get(key) == stamp:
                continue

            try:
                import torch

                state: Any = None
                if fpath.suffix.lower() == ".safetensors":
                    from safetensors.torch import load_file as _st_load_file

                    state = _st_load_file(str(fpath), device="cpu")
                else:
                    try:
                        state = torch.load(str(fpath), map_location="cpu", weights_only=True)
                    except TypeError:
                        state = torch.load(str(fpath), map_location="cpu")

                if isinstance(state, dict) and "clip_l" in state and "clip_g" in state and self.arch == "sdxl":
                    self.pipe.load_textual_inversion(
                        state["clip_l"],
                        token=trigger,
                        text_encoder=self.pipe.text_encoder,
                        tokenizer=self.pipe.tokenizer,
                    )
                    self.pipe.load_textual_inversion(
                        state["clip_g"],
                        token=trigger,
                        text_encoder=self.pipe.text_encoder_2,
                        tokenizer=self.pipe.tokenizer_2,
                    )
                else:
                    # Extract single-encoder embedding tensor if wrapped in A1111 dict
                    emb_tensor: Any = None
                    if isinstance(state, dict):
                        if isinstance(state.get("string_to_param"), dict):
                            vals = list(state["string_to_param"].values())
                            if vals:
                                emb_tensor = vals[0]
                        elif "emb_params" in state:
                            emb_tensor = state["emb_params"]
                        elif len(state) == 1:
                            emb_tensor = next(iter(state.values()))
                    elif hasattr(state, "shape"):
                        emb_tensor = state

                    if emb_tensor is not None and hasattr(emb_tensor, "shape") and self.arch == "sdxl":
                        dim = int(emb_tensor.shape[-1])
                        te1_dim = getattr(getattr(self.pipe.text_encoder, "config", None), "hidden_size", 768)
                        te2_dim = getattr(getattr(self.pipe.text_encoder_2, "config", None), "hidden_size", 1280)
                        if dim == te2_dim and getattr(self.pipe, "text_encoder_2", None) is not None:
                            self.pipe.load_textual_inversion(
                                emb_tensor,
                                token=trigger,
                                text_encoder=self.pipe.text_encoder_2,
                                tokenizer=self.pipe.tokenizer_2,
                            )
                        elif dim == te1_dim:
                            self.pipe.load_textual_inversion(
                                emb_tensor,
                                token=trigger,
                                text_encoder=self.pipe.text_encoder,
                                tokenizer=self.pipe.tokenizer,
                            )
                        else:
                            print(
                                f"[native_worker] warning: Embedding '{trigger}' dim {dim} does not match SDXL "
                                f"CLIP-L ({te1_dim}) or CLIP-G ({te2_dim}); skipping.",
                                file=sys.stderr,
                                flush=True,
                            )
                            continue
                    else:
                        self.pipe.load_textual_inversion(
                            emb_tensor if emb_tensor is not None else str(fpath),
                            token=trigger,
                            text_encoder=self.pipe.text_encoder,
                            tokenizer=self.pipe.tokenizer,
                        )

                self.loaded_embeddings[key] = stamp
                print(
                    f"[native_worker] Loaded Textual-Inversion embedding '{trigger}' from {fpath}",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[native_worker] warning: Failed to load embedding '{trigger}' ({exc}); continuing without it.",
                    file=sys.stderr,
                    flush=True,
                )

        return pos_out, neg_out

    @staticmethod
    def _tokenize_span(tokenizer: Any, text: str) -> list[int]:
        if hasattr(tokenizer, "encode"):
            try:
                return list(tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                pass
        out = tokenizer(text, add_special_tokens=False)
        ids = out["input_ids"] if isinstance(out, dict) else getattr(out, "input_ids", [])
        if ids and isinstance(ids[0], list):
            return list(ids[0])
        return list(ids)

    @staticmethod
    def _encode_clip_chunks(
        chunks: list[tuple[list[int], list[float], bool]],
        text_encoder: Any,
        *,
        arch: str,
        clip_skip: int,
        return_pooled: bool = False,
    ) -> tuple[Any, Any]:
        """Encode 77-token chunks with real clip_skip and A1111/Forge mean-preserving token scaling."""
        import torch

        device = getattr(text_encoder, "device", None)
        if device is None:
            try:
                device = next(text_encoder.parameters()).device
            except Exception:
                device = "cpu"

        cs = max(1, int(clip_skip or 1))
        chunk_hidden: list[Any] = []
        pooled_list: list[tuple[Any, float, bool]] = []

        for ids, weights, has_content in chunks:
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            enc_out = text_encoder(input_ids, output_hidden_states=True)
            hidden_states = getattr(enc_out, "hidden_states", None)

            if hidden_states is not None and len(hidden_states) > 0:
                if arch == "sdxl":
                    # SDXL standard: clip_skip=1 -> -2 (penultimate), 2 -> -3, 3 -> -4, 4 -> -5
                    idx = max(-len(hidden_states), -(cs + 1))
                    z = hidden_states[idx]
                else:
                    # SD 1.5 standard: clip_skip=1 -> -1, 2 -> -2, 3 -> -3, 4 -> -4 (+ final_layer_norm)
                    idx = max(-len(hidden_states), -cs)
                    z = hidden_states[idx]
                    final_ln = getattr(getattr(text_encoder, "text_model", None), "final_layer_norm", None)
                    if not callable(final_ln):
                        # transformers >= 5.6 flattens CLIPTextModel: final_layer_norm is on the model.
                        final_ln = getattr(text_encoder, "final_layer_norm", None)
                    if callable(final_ln):
                        z = final_ln(z)
            else:
                z = getattr(enc_out, "last_hidden_state", enc_out[0])

            # A1111/Forge mean-preserving per-token emphasis scaling (computed in fp32 for stability)
            if any(abs(w - 1.0) > 1e-6 for w in weights):
                z_f = z.float()
                orig_mean = z_f.mean()
                w_t = torch.tensor(weights, dtype=torch.float32, device=z.device).view(1, -1, 1)
                z_w = z_f * w_t
                new_mean = z_w.mean()
                if abs(float(new_mean)) > 1e-7:
                    z_w = z_w * (orig_mean / new_mean)
                z = z_w.to(dtype=z.dtype)

            chunk_hidden.append(z)

            if return_pooled:
                p = getattr(enc_out, "text_embeds", None)
                if p is None:
                    p = getattr(enc_out, "pooler_output", None)
                if p is None and isinstance(enc_out, (tuple, list)) and len(enc_out) > 0:
                    p = enc_out[0]
                # Compute chunk's mean content weight for multi-chunk pooled weighting
                content_w = [w for w in weights[1:-1] if abs(w - 1.0) > 1e-6]
                chunk_w = (sum(content_w) / len(content_w)) if content_w else 1.0
                pooled_list.append((p, max(0.05, float(chunk_w)), has_content))

        concat_hidden = torch.cat(chunk_hidden, dim=1).detach()

        pooled_out: Any = None
        if return_pooled and pooled_list:
            active = [(p, cw) for p, cw, hc in pooled_list if hc and p is not None]
            if not active:
                pooled_out = pooled_list[0][0].detach() if pooled_list[0][0] is not None else None
            elif len(active) == 1:
                pooled_out = active[0][0].detach()
            else:
                total_w = sum(cw for _, cw in active)
                acc = active[0][0].float() * (active[0][1] / total_w)
                for p, cw in active[1:]:
                    acc = acc + p.float() * (cw / total_w)
                pooled_out = acc.to(dtype=active[0][0].dtype).detach()

        return concat_hidden, pooled_out

    def _encode_pooled_only(self, text: str) -> list[float]:
        """Encode text through SDXL's CLIP-G (text_encoder_2) already in VRAM and return pooled vector."""
        import torch

        tok2 = getattr(self.pipe, "tokenizer_2", None)
        te2 = getattr(self.pipe, "text_encoder_2", None)
        if tok2 is None or te2 is None:
            return []
        device = next(te2.parameters()).device
        encoded = tok2(
            text or "",
            padding="max_length",
            max_length=getattr(tok2, "model_max_length", 77),
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoded.input_ids.to(device)
        with torch.inference_mode():
            out = te2(input_ids, output_hidden_states=False)
            pooled = out[0] if isinstance(out, (tuple, list)) else getattr(out, "text_embeds", out[0])
            return pooled[0].detach().float().cpu().flatten().tolist()

    def _load_preference_ratings(self, preferences_dir: str) -> list[dict[str, Any]]:
        if not preferences_dir:
            return []
        p = Path(preferences_dir) / "ratings.jsonl"
        if not p.is_file():
            return []
        by_ref: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        try:
            for raw_line in p.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if isinstance(rec, dict) and rec.get("image_ref"):
                    ref = str(rec["image_ref"])
                    if ref not in by_ref:
                        order.append(ref)
                    by_ref[ref] = rec
        except Exception:
            return []
        return [by_ref[k] for k in order]

    def _encode_prompts(
        self,
        prompt: str,
        negative_prompt: str,
        clip_skip: int,
        *,
        embeddings_dirs: Optional[list[Any]] = None,
    ) -> dict[str, Any]:
        r"""Native A1111/Forge-compatible 75-token chunked SDXL & SD 1.5 prompt encoder.

        Supports:
          - (word:1.3), ((word)), [word], nested emphasis, escaped \(cat\) with mean-preserving scaling
          - Real 75-token BREAK chunk boundaries (never flattened to ", ")
          - Real clip_skip layer selection on CLIP-L & CLIP-G
          - Weighted SDXL pooled embeddings
          - Textual-Inversion embeddings from Plinth's embeddings directory
        """
        pos_text, neg_text = self._load_textual_inversion_embeddings(
            prompt, negative_prompt, embeddings_dirs=embeddings_dirs
        )

        tokenizer = getattr(self.pipe, "tokenizer", None)
        text_encoder = getattr(self.pipe, "text_encoder", None)
        if tokenizer is None or text_encoder is None:
            # Minimal fallback for mock pipelines without tokenizer/text_encoder
            chunks = parse_weighted_prompt(pos_text)
            flat_pos = ", ".join("".join(t for t, _ in c).strip() for c in chunks if c)
            neg_chunks = parse_weighted_prompt(neg_text) if neg_text else []
            flat_neg = ", ".join("".join(t for t, _ in c).strip() for c in neg_chunks if c)
            return {"prompt": flat_pos, "negative_prompt": flat_neg}

        import torch

        def _make_chunks(tok: Any, text: str) -> list[tuple[list[int], list[float], bool]]:
            max_len = int(getattr(tok, "model_max_length", 77) or 77)
            bos = int(getattr(tok, "bos_token_id", 49406) if getattr(tok, "bos_token_id", None) is not None else 49406)
            eos = int(getattr(tok, "eos_token_id", 49407) if getattr(tok, "eos_token_id", None) is not None else 49407)
            pad_raw = getattr(tok, "pad_token_id", None)
            pad = int(pad_raw) if pad_raw is not None else eos
            return build_token_chunks(
                text,
                lambda s: self._tokenize_span(tok, s),
                bos_id=bos,
                eos_id=eos,
                pad_id=pad,
                max_length=max_len,
            )

        def _pad_chunk_list(
            chunks: list[tuple[list[int], list[float], bool]],
            target_count: int,
            tok: Any,
        ) -> list[tuple[list[int], list[float], bool]]:
            if len(chunks) >= target_count:
                return chunks
            max_len = int(getattr(tok, "model_max_length", 77) or 77)
            bos = int(getattr(tok, "bos_token_id", 49406) if getattr(tok, "bos_token_id", None) is not None else 49406)
            eos = int(getattr(tok, "eos_token_id", 49407) if getattr(tok, "eos_token_id", None) is not None else 49407)
            pad_raw = getattr(tok, "pad_token_id", None)
            pad = int(pad_raw) if pad_raw is not None else eos
            empty_ids = [bos, eos] + [pad] * max(0, max_len - 2)
            empty_w = [1.0] * len(empty_ids)
            return chunks + [(empty_ids, empty_w, False)] * (target_count - len(chunks))

        with torch.inference_mode():
            if self.arch == "sdxl" and getattr(self.pipe, "tokenizer_2", None) is not None and getattr(self.pipe, "text_encoder_2", None) is not None:
                tok1, te1 = self.pipe.tokenizer, self.pipe.text_encoder
                tok2, te2 = self.pipe.tokenizer_2, self.pipe.text_encoder_2

                pos_l = _make_chunks(tok1, pos_text)
                neg_l = _make_chunks(tok1, neg_text)
                pos_g = _make_chunks(tok2, pos_text)
                neg_g = _make_chunks(tok2, neg_text)

                num_chunks = max(len(pos_l), len(neg_l), len(pos_g), len(neg_g), 1)
                pos_l = _pad_chunk_list(pos_l, num_chunks, tok1)
                neg_l = _pad_chunk_list(neg_l, num_chunks, tok1)
                pos_g = _pad_chunk_list(pos_g, num_chunks, tok2)
                neg_g = _pad_chunk_list(neg_g, num_chunks, tok2)

                pos_l_h, _ = self._encode_clip_chunks(pos_l, te1, arch="sdxl", clip_skip=clip_skip, return_pooled=False)
                neg_l_h, _ = self._encode_clip_chunks(neg_l, te1, arch="sdxl", clip_skip=clip_skip, return_pooled=False)
                pos_g_h, pos_pooled = self._encode_clip_chunks(pos_g, te2, arch="sdxl", clip_skip=clip_skip, return_pooled=True)
                neg_g_h, neg_pooled = self._encode_clip_chunks(neg_g, te2, arch="sdxl", clip_skip=clip_skip, return_pooled=True)

                pos_embeds = torch.cat([pos_l_h, pos_g_h], dim=-1).detach()
                neg_embeds = torch.cat([neg_l_h, neg_g_h], dim=-1).detach()
                return {
                    "prompt_embeds": pos_embeds,
                    "pooled_prompt_embeds": pos_pooled,
                    "negative_prompt_embeds": neg_embeds,
                    "negative_pooled_prompt_embeds": neg_pooled,
                }

            pos_c = _make_chunks(tokenizer, pos_text)
            neg_c = _make_chunks(tokenizer, neg_text)
            num_chunks = max(len(pos_c), len(neg_c), 1)
            pos_c = _pad_chunk_list(pos_c, num_chunks, tokenizer)
            neg_c = _pad_chunk_list(neg_c, num_chunks, tokenizer)

            pos_embeds, _ = self._encode_clip_chunks(pos_c, text_encoder, arch=self.arch, clip_skip=clip_skip, return_pooled=False)
            neg_embeds, _ = self._encode_clip_chunks(neg_c, text_encoder, arch=self.arch, clip_skip=clip_skip, return_pooled=False)
            return {
                "prompt_embeds": pos_embeds,
                "negative_prompt_embeds": neg_embeds,
            }

    def _make_step_callback(self, total_steps: int, phase: str, base_pct: float, span_pct: float):
        def _cb(pipe: Any, step_index: int, timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
            if self._is_cancelled():
                raise GenerationCancelled("Generation cancelled by user.")
            step_num = step_index + 1
            pct = min(99.0, base_pct + (step_num / max(1, total_steps)) * span_pct)
            preview = None
            if step_num == 1 or step_num % 2 == 0 or step_num == total_steps:
                latents = callback_kwargs.get("latents")
                if latents is not None:
                    preview = _latent_to_preview_b64(latents, self.arch)
            emit(
                {
                    "type": "progress",
                    "phase": phase,
                    "current_step": step_num,
                    "total_steps": total_steps,
                    "percent": round(pct, 1),
                    "preview": preview,
                }
            )
            return callback_kwargs

        return _cb

    def _run_face_detailer(
        self,
        img: Image.Image,
        *,
        cond_kwargs: dict[str, Any],
        seed: int,
        cfg_scale: float,
        face_denoise: float,
        face_steps: int,
        face_padding: int,
        face_max_faces: int,
        sampler_name: str = "Euler",
        scheduler_name: str = "Automatic",
        face_cfg: Optional[float] = None,
    ) -> tuple[Image.Image, str]:
        import torch

        entries, note = _detect_faces_detailed(img, padding=face_padding, max_faces=face_max_faces)
        if not entries:
            return img, note

        device = "cuda" if torch.cuda.is_available() else "cpu"
        target_long_side = 768 if self.arch == "sdxl" else 512
        # Sensible softer face CFG (caps high base CFG at 5.0 to avoid overcooked skin/eyes)
        eff_cfg = float(face_cfg) if face_cfg is not None else min(float(cfg_scale), 5.0)
        out = img.copy()

        # Use a deterministic sampler during face detailing to avoid ancestral gaze/skin drift
        det_sampler = _deterministic_face_sampler(sampler_name)
        orig_scheduler = getattr(self.img2img_pipe, "scheduler", None)
        swapped_scheduler = False
        if orig_scheduler is not None and det_sampler.lower() != (sampler_name or "").strip().lower():
            try:
                self.img2img_pipe.scheduler = _build_scheduler(self.img2img_pipe, det_sampler, scheduler_name)
                swapped_scheduler = True
            except Exception as exc:
                print(
                    f"[native_worker] warning: Face Detailer could not switch to deterministic sampler "
                    f"'{det_sampler}' ({exc}); keeping current scheduler.",
                    file=sys.stderr,
                    flush=True,
                )

        try:
            for i, (box, face_rect) in enumerate(entries):
                if self._is_cancelled():
                    raise GenerationCancelled("Generation cancelled by user.")
                x1, y1, x2, y2 = box
                crop_w, crop_h = compute_aspect_preserving_crop_size(
                    x2 - x1,
                    y2 - y1,
                    target_long_side=target_long_side,
                    multiple=8,
                )
                crop = out.crop((x1, y1, x2, y2)).resize((crop_w, crop_h), Image.Resampling.LANCZOS)
                gen = torch.Generator(device=device).manual_seed(int(seed) + 101 + i)
                fd_diff_steps, fd_actual_steps = compute_hires_steps(face_steps, face_steps, face_denoise)
                cb = self._make_step_callback(fd_actual_steps, f"face_detailer ({i + 1}/{len(entries)})", 85.0, 14.0)
                kwargs: dict[str, Any] = {
                    **cond_kwargs,
                    "image": crop,
                    "strength": float(face_denoise),
                    "num_inference_steps": fd_diff_steps,
                    "guidance_scale": eff_cfg,
                    "generator": gen,
                    "callback_on_step_end": cb,
                    "callback_on_step_end_tensor_inputs": ["latents"],
                }
                if self.arch == "sdxl":
                    # Full-image original_size + exact crop top-left coords for SDXL micro-conditioning
                    kwargs["original_size"] = (img.height, img.width)
                    kwargs["target_size"] = (crop_h, crop_w)
                    kwargs["crops_coords_top_left"] = (y1, x1)
                with torch.inference_mode():
                    refined = self.img2img_pipe(**kwargs).images[0]
                out = blend_face_crop_feathered(
                    out,
                    refined,
                    box,
                    feather_ratio=0.18,
                    face_rect=face_rect,
                )
        finally:
            if swapped_scheduler and orig_scheduler is not None:
                self.img2img_pipe.scheduler = orig_scheduler

        return out, note

    def handle_txt2img(self, req: dict[str, Any]) -> dict[str, Any]:
        import torch

        self._clear_cancel()
        ckpt_path = req["checkpoint_path"]
        vae_path = req.get("vae_path")
        module_paths = req.get("module_paths") or []
        self._ensure_loaded(ckpt_path, vae_path=vae_path, module_paths=module_paths)

        clean_prompt, prompt_loras = extract_loras_and_clean_prompt(
            req.get("prompt", ""),
            extra_loras=req.get("loras") or [],
        )
        # Merge resolved paths from req["resolved_loras"] if provided
        resolved_loras = req.get("resolved_loras") or prompt_loras
        want_compile = bool(req.get("torch_compile", False))
        # Apply the compile toggle BEFORE LoRA sync so turning compile off never recompiles mid-sync.
        self._sync_torch_compile(want_compile)
        self._sync_loras(resolved_loras, keep_compiled=want_compile)
        self._sync_torch_compile(want_compile)

        sampler_name = req.get("sampler_name") or "Euler a"
        scheduler_name = req.get("scheduler") or "Karras"
        self.pipe.scheduler = _build_scheduler(self.pipe, sampler_name, scheduler_name)
        self.img2img_pipe.scheduler = self.pipe.scheduler

        width = round_to_8(req.get("width", 832))
        height = round_to_8(req.get("height", 1152))
        steps = max(1, int(req.get("steps", 28)))
        cfg_scale = float(req.get("cfg_scale", 6.5))
        clip_skip = _resolve_generation_clip_skip(req, ckpt_path)
        n_iter = max(1, min(8, int(req.get("n_iter", 1))))
        base_seed = resolve_seed(req.get("seed", -1))

        enable_hr = bool(req.get("enable_hr", False))
        hr_scale = float(req.get("hr_scale", 1.5))
        hr_upscaler = str(req.get("hr_upscaler") or "Latent")
        hr_steps_raw = int(req.get("hr_second_pass_steps", 0))
        denoising = float(req.get("denoising_strength", 0.35))
        hr_diff_steps, hr_actual_steps = compute_hires_steps(steps, hr_steps_raw, denoising)
        hr_cfg_raw = float(req.get("hr_cfg", 0) or 0)
        hr_cfg = hr_cfg_raw if hr_cfg_raw > 0 else cfg_scale

        enable_fd = bool(req.get("enable_face_detailer", False))
        face_denoise = float(req.get("face_denoise", 0.4))
        face_steps = int(req.get("face_steps", 16))
        face_padding = int(req.get("face_padding", 48))
        face_max_faces = int(req.get("face_max_faces", 3))

        cond_kwargs: dict[str, Any] = {}
        base_out: Any = None
        hr_input: Any = None
        img: Any = None
        had_error = False
        try:
            cond_kwargs = self._encode_prompts(
                clean_prompt,
                req.get("negative_prompt", ""),
                clip_skip,
                embeddings_dirs=req.get("embeddings_dirs"),
            )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            upscaler_dirs = [Path(p) for p in (req.get("upscaler_dirs") or [])]
            use_latent_hr = enable_hr and is_latent_upscaler(hr_upscaler)
            free_vram, total_vram = _cuda_vram_info() if device == "cuda" else (0, 0)
            max_batch = recommended_txt2img_batch_size(
                free_vram,
                total_vram,
                enable_hr=enable_hr,
                width=width,
                height=height,
            )

            images_b64: list[str] = []
            all_seeds: list[int] = []
            infotexts: list[str] = []
            notes: list[str] = list(self.lora_warnings)

            # Non-destructive pooled-only live preference steering (first ~65-70% of base steps only; OFF in HR & FD)
            improve_while_generating = bool(req.get("improve_while_generating", False))
            steering_strength = float(req.get("steering_strength", DEFAULT_STEERING_STRENGTH))
            steering_info: Optional[dict[str, Any]] = None
            steered_pooled_pos: Any = None
            steered_pooled_neg: Any = None
            steering_cutoff_step = compute_steering_cutoff_step(steps)
            if (
                improve_while_generating
                and self.arch == "sdxl"
                and cond_kwargs.get("pooled_prompt_embeds") is not None
            ):
                pref_ratings = self._load_preference_ratings(str(req.get("preferences_dir") or ""))
                fam = infer_model_family(Path(ckpt_path).name, path=ckpt_path)
                st_res = compute_steering_direction(
                    pref_ratings,
                    self._encode_pooled_only,
                    model_family=fam,
                    active_checkpoint=Path(ckpt_path).name,
                    active_loras=resolved_loras,
                    requested_strength=steering_strength,
                    pooled_cache=self._steering_pooled_cache,
                )
                if st_res.get("active") and st_res.get("direction"):
                    steered_pooled_pos, steered_pooled_neg = apply_pooled_steering_tensor(
                        cond_kwargs["pooled_prompt_embeds"],
                        cond_kwargs.get("negative_pooled_prompt_embeds"),
                        st_res["direction"],
                        float(st_res["alpha"]),
                    )
                    steering_info = {
                        "active": True,
                        "version": STEERING_VERSION,
                        "alpha": float(st_res["alpha"]),
                        "scope": str(st_res.get("scope") or ""),
                        "up_count": int(st_res.get("up_count") or 0),
                        "down_count": int(st_res.get("down_count") or 0),
                        "steering_hash": str(st_res.get("steering_hash") or ""),
                    }
                    notes.append(str(st_res.get("status_text") or "Live steering active"))
                else:
                    if st_res.get("status_text"):
                        notes.append(str(st_res["status_text"]))

            def _run_base_chunk(chunk_seeds: list[int], base_pct: float, base_span: float) -> Any:
                base_cb = self._make_step_callback(steps, "base", base_pct, base_span)
                if len(chunk_seeds) == 1:
                    gen: Any = torch.Generator(device=device).manual_seed(chunk_seeds[0])
                else:
                    gen = [torch.Generator(device=device).manual_seed(s) for s in chunk_seeds]

                base_cond = dict(cond_kwargs)
                cb = base_cb
                cb_inputs = ["latents"]
                if steering_info and steered_pooled_pos is not None:
                    base_cond["pooled_prompt_embeds"] = steered_pooled_pos
                    if steered_pooled_neg is not None:
                        base_cond["negative_pooled_prompt_embeds"] = steered_pooled_neg
                    pipe_cb_inputs = set(getattr(self.pipe, "_callback_tensor_inputs", []) or [])
                    if "add_text_embeds" in pipe_cb_inputs:
                        cb_inputs = ["latents", "add_text_embeds"]
                        orig_pos = cond_kwargs["pooled_prompt_embeds"]
                        orig_neg = cond_kwargs.get("negative_pooled_prompt_embeds")
                        do_cfg = cfg_scale > 1.0
                        swapped = {"done": False}

                        def _steering_cb(pipe_obj: Any, step_idx: int, timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
                            out_kw = base_cb(pipe_obj, step_idx, timestep, callback_kwargs)
                            if not swapped["done"] and step_idx >= steering_cutoff_step:
                                swapped["done"] = True
                                cur_ate = out_kw.get("add_text_embeds")
                                if cur_ate is not None:
                                    b_sz = len(chunk_seeds)
                                    pos_rep = orig_pos.repeat(b_sz, 1) if b_sz > 1 else orig_pos
                                    if do_cfg and orig_neg is not None:
                                        neg_rep = orig_neg.repeat(b_sz, 1) if b_sz > 1 else orig_neg
                                        unsteered_ate = torch.cat([neg_rep, pos_rep], dim=0)
                                    else:
                                        unsteered_ate = pos_rep
                                    if unsteered_ate.shape == cur_ate.shape:
                                        out_kw["add_text_embeds"] = unsteered_ate.to(
                                            device=cur_ate.device, dtype=cur_ate.dtype
                                        )
                            return out_kw

                        cb = _steering_cb

                pipe_kwargs: dict[str, Any] = {
                    **base_cond,
                    "width": width,
                    "height": height,
                    "num_inference_steps": steps,
                    "guidance_scale": cfg_scale,
                    "generator": gen,
                    "callback_on_step_end": cb,
                    "callback_on_step_end_tensor_inputs": cb_inputs,
                }
                if len(chunk_seeds) > 1:
                    pipe_kwargs["num_images_per_prompt"] = len(chunk_seeds)
                if self.arch == "sdxl":
                    pipe_kwargs["original_size"] = (height, width)
                    pipe_kwargs["target_size"] = (height, width)
                    pipe_kwargs["crops_coords_top_left"] = (0, 0)
                if use_latent_hr:
                    pipe_kwargs["output_type"] = "latent"
                with torch.inference_mode():
                    return self.pipe(**pipe_kwargs).images

            def _run_hr_chunk(
                base_items: Any,
                chunk_seeds: list[int],
                target_w: int,
                target_h: int,
                hr_pct: float,
                hr_span: float,
            ) -> list[Image.Image]:
                # Hires Fix runs and decodes ONE image at a time. A batched FP32 VAE decode/encode at
                # Hires size (e.g. 2x 1664x2304) multiplies peak activations and can OOM a 48 GB GPU.
                if len(chunk_seeds) > 1:
                    outs: list[Image.Image] = []
                    for ci, c_seed in enumerate(chunk_seeds):
                        single_base = base_items[ci : ci + 1] if use_latent_hr else [base_items[ci]]
                        outs.extend(
                            _run_hr_chunk(
                                single_base,
                                [c_seed],
                                target_w,
                                target_h,
                                hr_pct + (ci / float(len(chunk_seeds))) * hr_span,
                                hr_span / float(len(chunk_seeds)),
                            )
                        )
                        single_base = None
                    return outs
                if use_latent_hr:
                    import torch.nn.functional as F

                    lat_h = max(8, target_h // 8)
                    lat_w = max(8, target_w // 8)
                    if "nearest" in hr_upscaler.lower():
                        hr_in: Any = F.interpolate(base_items, size=(lat_h, lat_w), mode="nearest")
                    else:
                        hr_in = F.interpolate(base_items, size=(lat_h, lat_w), mode="bicubic", antialias=True)
                else:
                    if len(chunk_seeds) == 1:
                        hr_in = _upscale_image(base_items[0], hr_upscaler, target_w, target_h, upscaler_dirs)
                    else:
                        hr_in = [
                            _upscale_image(im, hr_upscaler, target_w, target_h, upscaler_dirs)
                            for im in base_items
                        ]

                hr_cb = self._make_step_callback(hr_actual_steps, "hires", hr_pct, hr_span)
                if len(chunk_seeds) == 1:
                    gen_hr: Any = torch.Generator(device=device).manual_seed(chunk_seeds[0])
                    hr_cond = cond_kwargs
                else:
                    gen_hr = [torch.Generator(device=device).manual_seed(s) for s in chunk_seeds]
                    hr_cond = _repeat_cond_kwargs(cond_kwargs, len(chunk_seeds))
                hr_kwargs: dict[str, Any] = {
                    **hr_cond,
                    "image": hr_in,
                    "strength": denoising,
                    "num_inference_steps": hr_diff_steps,
                    "guidance_scale": hr_cfg,
                    "generator": gen_hr,
                    "callback_on_step_end": hr_cb,
                    "callback_on_step_end_tensor_inputs": ["latents"],
                }
                if self.arch == "sdxl":
                    hr_kwargs["original_size"] = (target_h, target_w)
                    hr_kwargs["target_size"] = (target_h, target_w)
                    hr_kwargs["crops_coords_top_left"] = (0, 0)
                try:
                    with torch.inference_mode():
                        return list(self.img2img_pipe(**hr_kwargs).images)
                finally:
                    hr_kwargs.clear()
                    hr_in = None
                    self._release_cuda_memory(full=False)

            idx = 0
            while idx < n_iter:
                if self._is_cancelled():
                    raise GenerationCancelled("Generation cancelled by user.")
                chunk_len = min(max(1, max_batch), n_iter - idx)
                chunk_seeds = [base_seed + idx + k for k in range(chunk_len)]
                chunk_base_pct = 5.0 + (idx / float(n_iter)) * 90.0
                chunk_total_span = (chunk_len / float(n_iter)) * 90.0
                base_span = chunk_total_span * (0.58 if enable_hr else (0.82 if enable_fd else 0.98))

                # Run base generation (batched when chunk_len > 1, with OOM fallback to batch 1)
                try:
                    base_out = _run_base_chunk(chunk_seeds, chunk_base_pct, base_span)
                except GenerationCancelled:
                    raise
                except Exception as exc:
                    if len(chunk_seeds) > 1 and _is_cuda_oom(exc):
                        max_batch = 1
                        base_out = None
                        self._release_cuda_memory(full=True)
                        chunk_seeds = [chunk_seeds[0]]
                        chunk_len = 1
                        chunk_total_span = (1.0 / float(n_iter)) * 90.0
                        base_span = chunk_total_span * (0.58 if enable_hr else (0.82 if enable_fd else 0.98))
                        base_out = _run_base_chunk(chunk_seeds, chunk_base_pct, base_span)
                    else:
                        raise

                final_w, final_h = width, height
                if enable_hr:
                    if self._is_cancelled():
                        raise GenerationCancelled("Generation cancelled by user.")
                    # Drop cached base-pass blocks before the larger Hires Fix pass allocates.
                    self._release_cuda_memory(full=False)
                    target_w = round_to_8(width * hr_scale)
                    target_h = round_to_8(height * hr_scale)
                    final_w, final_h = target_w, target_h
                    hr_pct = chunk_base_pct + base_span
                    hr_span = chunk_total_span * (0.28 if enable_fd else 0.40)
                    try:
                        chunk_imgs = _run_hr_chunk(base_out, chunk_seeds, target_w, target_h, hr_pct, hr_span)
                    except GenerationCancelled:
                        raise
                    except Exception as exc:
                        if len(chunk_seeds) > 1 and _is_cuda_oom(exc):
                            max_batch = 1
                            self._release_cuda_memory(full=True)
                            chunk_imgs = []
                            for ci, c_seed in enumerate(chunk_seeds):
                                single_base = base_out[ci : ci + 1] if use_latent_hr else [base_out[ci]]
                                chunk_imgs.extend(
                                    _run_hr_chunk(
                                        single_base,
                                        [c_seed],
                                        target_w,
                                        target_h,
                                        hr_pct + (ci / float(len(chunk_seeds))) * hr_span,
                                        hr_span / float(len(chunk_seeds)),
                                    )
                                )
                        else:
                            raise
                    base_out = None
                else:
                    chunk_imgs = list(base_out)
                    base_out = None

                for used_seed, img in zip(chunk_seeds, chunk_imgs):
                    all_seeds.append(used_seed)
                    if enable_fd:
                        img, fd_note = self._run_face_detailer(
                            img,
                            cond_kwargs=cond_kwargs,
                            seed=used_seed,
                            cfg_scale=cfg_scale,
                            face_denoise=face_denoise,
                            face_steps=face_steps,
                            face_padding=face_padding,
                            face_max_faces=face_max_faces,
                            sampler_name=sampler_name,
                            scheduler_name=scheduler_name,
                        )
                        if fd_note:
                            notes.append(fd_note)

                    params_text = build_a1111_parameters(
                        prompt=clean_prompt,
                        negative_prompt=req.get("negative_prompt", ""),
                        steps=steps,
                        sampler=sampler_name,
                        scheduler=scheduler_name,
                        cfg_scale=cfg_scale,
                        seed=used_seed,
                        # A1111/Forge convention: Size is the BASE resolution; Hires upscale carries the factor.
                        width=width,
                        height=height,
                        model=Path(ckpt_path).stem,
                        model_hash=checkpoint_autov2(ckpt_path),
                        clip_skip=clip_skip,
                        vae=Path(vae_path).name if vae_path else "",
                        text_encoders=[Path(m).name for m in module_paths if m != vae_path],
                        enable_hr=enable_hr,
                        hr_scale=hr_scale,
                        hr_steps=hr_steps_raw,
                        hr_upscaler=hr_upscaler,
                        hr_cfg=hr_cfg_raw if hr_cfg_raw > 0 else None,
                        denoising_strength=denoising,
                        enable_face_detailer=enable_fd,
                        face_denoise=face_denoise,
                        face_steps=face_steps,
                        face_padding=face_padding,
                        face_max_faces=face_max_faces,
                        loras=resolved_loras,
                        engine="Plinth Native",
                        steering_info=steering_info,
                    )
                    png_bytes = embed_png_parameters(img, params_text)
                    images_b64.append(base64.b64encode(png_bytes).decode("ascii"))
                    infotexts.append(params_text)
                    img = None

                chunk_imgs = []
                idx += len(chunk_seeds)

            return {
                "images": images_b64,
                "all_seeds": all_seeds,
                "seed": all_seeds[0] if all_seeds else base_seed,
                "infotexts": infotexts,
                "notes": notes,
                "checkpoint": Path(ckpt_path).name,
                "arch": self.arch,
                "steering_info": steering_info,
            }
        except Exception:
            had_error = True
            raise
        finally:
            cond_kwargs.clear()
            base_out = None
            hr_input = None
            img = None
            self._restore_vae_dtype()
            _, _total_vram = _cuda_vram_info()
            self._release_cuda_memory(full=(had_error or not should_skip_full_cuda_flush(_total_vram)))

    def handle_hires_fix(self, req: dict[str, Any]) -> dict[str, Any]:
        import torch

        self._clear_cancel()
        ckpt_path = req["checkpoint_path"]
        vae_path = req.get("vae_path")
        module_paths = req.get("module_paths") or []
        self._ensure_loaded(ckpt_path, vae_path=vae_path, module_paths=module_paths)

        clean_prompt, prompt_loras = extract_loras_and_clean_prompt(
            req.get("prompt", ""),
            extra_loras=req.get("loras") or [],
        )
        resolved_loras = req.get("resolved_loras") or prompt_loras
        want_compile = bool(req.get("torch_compile", False))
        # Apply the compile toggle BEFORE LoRA sync so turning compile off never recompiles mid-sync.
        self._sync_torch_compile(want_compile)
        self._sync_loras(resolved_loras, keep_compiled=want_compile)
        self._sync_torch_compile(want_compile)

        sampler_name = req.get("sampler_name") or "Euler a"
        scheduler_name = req.get("scheduler") or "Karras"
        self.pipe.scheduler = _build_scheduler(self.pipe, sampler_name, scheduler_name)
        self.img2img_pipe.scheduler = self.pipe.scheduler

        raw_b64 = str(req["image_b64"])
        if "," in raw_b64 and raw_b64.startswith("data:"):
            raw_b64 = raw_b64.split(",", 1)[1]
        src_img = ImageOps.exif_transpose(Image.open(io.BytesIO(base64.b64decode(raw_b64)))).convert("RGB")
        # Base (pre-upscale) dimensions for A1111-compatible "Size:" metadata.
        base_w, base_h = int(src_img.width), int(src_img.height)

        hr_scale = float(req.get("hr_scale", 1.5))
        req_tw = int(req.get("target_width") or 0)
        req_th = int(req.get("target_height") or 0)
        if req_tw > 0 and req_th > 0:
            target_w = round_to_8(min(3072, max(64, req_tw)))
            target_h = round_to_8(min(3072, max(64, req_th)))
        else:
            target_w = round_to_8(min(3072, src_img.width * hr_scale))
            target_h = round_to_8(min(3072, src_img.height * hr_scale))
        upscaler = str(req.get("hr_upscaler") or "Latent")
        upscaler_dirs = [Path(p) for p in (req.get("upscaler_dirs") or [])]

        base_steps = max(1, int(req.get("steps", 28)))
        hr_steps_raw = int(req.get("hr_second_pass_steps", 0))
        denoising = float(req.get("denoising_strength", 0.35))
        hr_diff_steps, hr_actual_steps = compute_hires_steps(base_steps, hr_steps_raw, denoising)
        cfg_scale = float(req.get("cfg_scale", 6.5))
        hr_cfg_raw = float(req.get("hr_cfg", 0) or 0)
        hr_cfg = hr_cfg_raw if hr_cfg_raw > 0 else cfg_scale
        clip_skip = _resolve_generation_clip_skip(req, ckpt_path)
        used_seed = resolve_seed(req.get("seed", -1))

        up_img: Any = None
        out_img: Any = None
        cond_kwargs: dict[str, Any] = {}
        hr_kwargs: dict[str, Any] = {}
        had_hr_error = False
        try:
            up_img = _upscale_image(src_img, upscaler, target_w, target_h, upscaler_dirs)
            src_img = None
            if self._is_cancelled():
                raise GenerationCancelled("Generation cancelled by user.")
            cond_kwargs = self._encode_prompts(
                clean_prompt,
                req.get("negative_prompt", ""),
                clip_skip,
                embeddings_dirs=req.get("embeddings_dirs"),
            )
            device = "cuda" if torch.cuda.is_available() else "cpu"
            gen = torch.Generator(device=device).manual_seed(used_seed)
            cb = self._make_step_callback(hr_actual_steps, "hires", 5.0, 92.0)

            hr_kwargs = {
                **cond_kwargs,
                "image": up_img,
                "strength": denoising,
                "num_inference_steps": hr_diff_steps,
                "guidance_scale": hr_cfg,
                "generator": gen,
                "callback_on_step_end": cb,
            }
            if self.arch == "sdxl":
                hr_kwargs["original_size"] = (target_h, target_w)
                hr_kwargs["target_size"] = (target_h, target_w)
                hr_kwargs["crops_coords_top_left"] = (0, 0)

            with torch.inference_mode():
                out_img = self.img2img_pipe(**hr_kwargs).images[0]

            params_text = build_a1111_parameters(
                prompt=clean_prompt,
                negative_prompt=req.get("negative_prompt", ""),
                steps=base_steps,
                sampler=sampler_name,
                scheduler=scheduler_name,
                cfg_scale=cfg_scale,
                seed=used_seed,
                width=base_w,
                height=base_h,
                model=Path(ckpt_path).stem,
                model_hash=checkpoint_autov2(ckpt_path),
                clip_skip=clip_skip,
                vae=Path(vae_path).name if vae_path else "",
                text_encoders=[Path(m).name for m in module_paths if m != vae_path],
                enable_hr=True,
                hr_scale=hr_scale,
                hr_steps=hr_steps_raw,
                hr_upscaler=upscaler,
                hr_cfg=hr_cfg_raw if hr_cfg_raw > 0 else None,
                denoising_strength=denoising,
                loras=resolved_loras,
                engine="Plinth Native",
            )
            png_bytes = embed_png_parameters(out_img, params_text)
        except Exception:
            had_hr_error = True
            raise
        finally:
            cond_kwargs.clear()
            hr_kwargs.clear()
            src_img = None
            up_img = None
            out_img = None
            self._restore_vae_dtype()
            _, _total_vram = _cuda_vram_info()
            self._release_cuda_memory(full=(had_hr_error or not should_skip_full_cuda_flush(_total_vram)))
        return {
            "images": [base64.b64encode(png_bytes).decode("ascii")],
            "all_seeds": [used_seed],
            "seed": used_seed,
            "infotexts": [params_text],
            "target_width": target_w,
            "target_height": target_h,
            "notes": list(self.lora_warnings),
        }

    def _offload_pipeline_for_upscaler(self) -> bool:
        """Move a resident SDXL/Pony pipeline to CPU so tiled spandrel upscaling gets the GPU alone.

        Leaving the checkpoint on CUDA while spandrel runs forces CUDA unified-memory / host-RAM
        spilling on tight pods, and allocator pressure grows across consecutive upscales.
        Returns True when the pipeline was moved and must be restored afterwards.
        """
        if self.pipe is None:
            return False
        try:
            import torch

            if not torch.cuda.is_available():
                return False
        except Exception:
            return False
        try:
            dev = getattr(self.pipe, "device", None)
            dev_type = getattr(dev, "type", None) or str(dev or "")
            if str(dev_type).startswith("cpu"):
                return False
        except Exception:
            pass
        moved = False
        try:
            self.pipe.to("cpu")
            moved = True
        except Exception:
            moved = False
        if self.img2img_pipe is not None and self.img2img_pipe is not self.pipe:
            try:
                self.img2img_pipe.to("cpu")
            except Exception:
                pass
        if moved:
            self._release_cuda_memory(full=True)
        return moved

    def _restore_pipeline_after_upscaler(self, was_offloaded: bool) -> None:
        """Move a pipeline offloaded for spandrel back onto CUDA (Generate expects it resident)."""
        if not was_offloaded or self.pipe is None:
            return
        try:
            import torch

            if not torch.cuda.is_available():
                return
            self.pipe.to("cuda")
            if self.img2img_pipe is not None and self.img2img_pipe is not self.pipe:
                try:
                    self.img2img_pipe.to("cuda")
                except Exception:
                    pass
        except Exception as exc:
            print(f"[native_worker] Could not restore pipeline to CUDA after upscale: {exc}", file=sys.stderr)

    def handle_upscale(self, req: dict[str, Any]) -> dict[str, Any]:
        """Standalone Topaz-style tiled upscaling with optional tiled SDXL/Pony fine-detail pass."""
        self._clear_cancel()
        image_path = req.get("image_path")
        output_path = req.get("output_path")
        if image_path:
            src_img = Image.open(str(image_path)).convert("RGB")
        elif req.get("image_b64"):
            raw_b64 = str(req["image_b64"])
            if "," in raw_b64 and raw_b64.startswith("data:"):
                raw_b64 = raw_b64.split(",", 1)[1]
            src_img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
        else:
            raise ValueError("image_path or image_b64 is required.")

        src_w, src_h = src_img.size
        scale = max(1.0, min(4.0, float(req.get("scale", 2.0))))
        target_w = max(1, int(round(src_w * scale)))
        target_h = max(1, int(round(src_h * scale)))
        upscaler_name = str(req.get("upscaler_model") or "Lanczos").strip()
        upscaler_dirs = [Path(p) for p in (req.get("upscaler_dirs") or [])]
        tile_size = max(128, min(2048, int(req.get("tile_size") or 512)))
        tile_overlap = max(0, min(tile_size // 2 - 1, int(req.get("tile_overlap") or 64)))
        detail_strength = max(0.0, min(0.6, float(req.get("detail_strength") or 0.0)))
        detail_ckpt = str(req.get("detail_checkpoint_path") or "").strip()
        output_format = str(req.get("output_format") or "png").strip().lower()
        if output_format == "jpeg":
            output_format = "jpg"
        if output_format not in ("png", "jpg", "webp"):
            output_format = "png"
        jpg_quality = max(50, min(100, int(req.get("jpg_quality") or 95)))

        emit(
            {
                "type": "progress",
                "phase": "preparing",
                "current_step": 0,
                "total_steps": 1,
                "percent": 3.0,
                "message": "Preparing…",
            }
        )

        up_img: Any = None
        out_img: Any = None
        used_detail = False
        detail_warning = ""
        pipeline_offloaded = False
        had_up_error = False
        up_stats: dict[str, Any] = {}
        detail_batch_used = 0
        t_up_start = time.perf_counter()
        free_vram, total_vram = _cuda_vram_info()
        try:
            # On 48GB+ GPUs with ample free VRAM, keep the Generate pipeline resident during spandrel.
            # On 12-24GB GPUs (or unknown VRAM), offload to CPU first to prevent unified-memory spilling.
            if should_keep_pipeline_resident_for_upscaler(free_vram, total_vram):
                pipeline_offloaded = False
            else:
                pipeline_offloaded = self._offload_pipeline_for_upscaler()
            up_span = 52.0 if detail_strength > 0 else 88.0

            def _up_progress(cur: int, tot: int) -> None:
                pct = 5.0 + (cur / max(1, tot)) * up_span
                emit(
                    {
                        "type": "progress",
                        "phase": "upscaling",
                        "current_step": cur,
                        "total_steps": tot,
                        "percent": round(pct, 1),
                        "message": f"Upscaling tiles ({cur}/{tot})…",
                    }
                )

            try:
                up_img = _upscale_image(
                    src_img,
                    upscaler_name,
                    target_w,
                    target_h,
                    upscaler_dirs,
                    tile_size=tile_size,
                    tile_overlap=tile_overlap,
                    progress_cb=_up_progress,
                    cancel_check=self._is_cancelled,
                    stats=up_stats,
                )
            except GenerationCancelled:
                raise
            except Exception as exc:
                if _is_cuda_oom(exc) and not pipeline_offloaded:
                    # OOM fallback: evict cached upscaler, offload resident pipeline to CPU, flush, and retry once at batch=1
                    evict_spandrel_cache()
                    pipeline_offloaded = self._offload_pipeline_for_upscaler()
                    self._release_cuda_memory(full=True)
                    up_img = _upscale_image(
                        src_img,
                        upscaler_name,
                        target_w,
                        target_h,
                        upscaler_dirs,
                        tile_size=tile_size,
                        tile_overlap=tile_overlap,
                        progress_cb=_up_progress,
                        cancel_check=self._is_cancelled,
                        tile_batch_size=1,
                        cache_model=False,
                        stats=up_stats,
                    )
                    up_stats["oom_retry_batch1"] = True
                else:
                    raise
            src_img = None

            if self._is_cancelled():
                raise GenerationCancelled("Upscaling cancelled by user.")

            if detail_strength > 0.0:
                import math
                import torch

                # The detail pass needs the checkpoint on the GPU again.
                self._restore_pipeline_after_upscaler(pipeline_offloaded)
                pipeline_offloaded = False

                ckpt_to_load = detail_ckpt or self.loaded_checkpoint or ""
                if not ckpt_to_load:
                    raise RuntimeError(
                        "Fine Detail requires a checkpoint. Load one in Generate or choose a Detail checkpoint under Advanced."
                    )
                detail_warning = _detect_detail_checkpoint_warning(ckpt_to_load)
                emit(
                    {
                        "type": "progress",
                        "phase": "detailing",
                        "current_step": 0,
                        "total_steps": 1,
                        "percent": 58.0,
                        "message": "Loading checkpoint for fine detail…",
                    }
                )
                self._ensure_loaded(
                    ckpt_to_load,
                    vae_path=req.get("vae_path"),
                    module_paths=req.get("module_paths") or [],
                )
                self._sync_loras([])
                # Deterministic Euler scheduler (never ancestral) for strict photo fidelity
                self.pipe.scheduler = _build_scheduler(self.pipe, "Euler", "Karras")
                self.img2img_pipe.scheduler = self.pipe.scheduler

                # Empty prompt + empty negative prompt + CFG 1.0 (no generic face/lighting pull or Pony tag mismatch)
                cond_kwargs = self._encode_prompts("", "", 2)
                # Standard ~20-step schedule so low detail_strength (0.05–0.25) executes 2–5 actual steps
                diff_steps = 20
                if int(diff_steps * detail_strength) < 2:
                    diff_steps = max(20, int(math.ceil(2.0 / max(detail_strength, 1e-4))))
                device = "cuda" if torch.cuda.is_available() else "cpu"
                base_seed = resolve_seed(req.get("seed", 42))

                # Ensure FP32 VAE at >=16GB VRAM for clean roundtrip
                vae = getattr(self.img2img_pipe, "vae", None)
                total_vram_bytes = 0
                if device == "cuda":
                    try:
                        total_vram_bytes = int(torch.cuda.get_device_properties(0).total_memory)
                    except Exception:
                        total_vram_bytes = 0
                if vae is not None and should_upcast_vae(total_vram_bytes, self.arch):
                    vae_cfg = getattr(vae, "config", None)
                    if vae_cfg is not None and hasattr(vae_cfg, "force_upcast"):
                        vae_cfg.force_upcast = True

                # Deterministic VAE encoding via latent_dist.mode() when available
                orig_vae_encode = getattr(vae, "encode", None) if vae is not None else None
                if callable(orig_vae_encode):
                    def _deterministic_encode(*args: Any, **kwargs: Any) -> Any:
                        enc_out = orig_vae_encode(*args, **kwargs)
                        dist = getattr(enc_out, "latent_dist", None)
                        if dist is not None and callable(getattr(dist, "mode", None)):
                            dist.sample = lambda generator=None, _d=dist: _d.mode()
                        return enc_out

                    vae.encode = _deterministic_encode

                detail_tile_size = 1024
                detail_overlap = 128
                up_w, up_h = up_img.size

                def _detail_tile(tile_pil: Image.Image, coords: tuple[int, int, int, int]) -> Image.Image:
                    if self._is_cancelled():
                        raise GenerationCancelled("Upscaling cancelled by user.")
                    tile_x, tile_y, _, _ = coords
                    tw, th = tile_pil.size
                    rw = max(64, round_to_8(tw))
                    rh = max(64, round_to_8(th))
                    work = tile_pil if (rw == tw and rh == th) else tile_pil.resize((rw, rh), Image.Resampling.LANCZOS)
                    # Single fixed seed across all tiles for consistent grain & texture
                    gen = torch.Generator(device=device).manual_seed(base_seed)
                    kwargs: dict[str, Any] = {
                        **cond_kwargs,
                        "image": work,
                        "strength": detail_strength,
                        "num_inference_steps": diff_steps,
                        "guidance_scale": 1.0,
                        "generator": gen,
                    }
                    if self.arch == "sdxl":
                        kwargs["original_size"] = (up_h, up_w)
                        kwargs["target_size"] = (up_h, up_w)
                        kwargs["crops_coords_top_left"] = (tile_y, tile_x)
                    with torch.inference_mode():
                        refined = self.img2img_pipe(**kwargs).images[0]
                    if refined.size != (tw, th):
                        refined = refined.resize((tw, th), Image.Resampling.LANCZOS)
                    return refined

                def _detail_progress(cur: int, tot: int) -> None:
                    pct = 60.0 + (cur / max(1, tot)) * 33.0
                    emit(
                        {
                            "type": "progress",
                            "phase": "detailing",
                            "current_step": cur,
                            "total_steps": tot,
                            "percent": round(pct, 1),
                            "message": f"Adding subtle detail ({cur}/{tot})…",
                        }
                    )

                detail_free_vram, detail_total_vram = _cuda_vram_info() if device == "cuda" else (0, 0)
                detail_batch_size = recommended_detail_tile_batch(detail_free_vram, detail_total_vram)
                detail_batch_used = detail_batch_size

                def _detail_tile_batch(
                    tile_pils: list[Image.Image],
                    coords_list: list[tuple[int, int, int, int]],
                ) -> list[Image.Image]:
                    # Diffusers' SDXL img2img accepts only ONE crops_coords_top_left tuple and repeats it
                    # across the batch, so a batched call would condition every tile on tile 0's crop.
                    # Run fine-detail tiles one at a time so each tile gets its own exact
                    # crops_coords_top_left=(tile_y, tile_x), identical to the unbatched path.
                    return [
                        _detail_tile(tile_pil, coords)
                        for tile_pil, coords in zip(tile_pils, coords_list)
                    ]

                try:
                    detail_blended, _ = run_tiled_upscale(
                        up_img,
                        _detail_tile,
                        tile_size=detail_tile_size,
                        tile_overlap=detail_overlap,
                        progress_cb=_detail_progress,
                        cancel_check=self._is_cancelled,
                        pass_coords=True,
                        tile_batch_fn=_detail_tile_batch if detail_batch_size > 1 else None,
                        batch_size=detail_batch_size,
                    )
                finally:
                    if vae is not None and callable(orig_vae_encode):
                        vae.encode = orig_vae_encode

                # Hard fidelity lock: transfer ONLY high-frequency CIE LAB luminance residual
                out_img = apply_lab_highpass_detail(up_img, detail_blended, detail_strength)
                detail_blended = None
                used_detail = True
            else:
                out_img = up_img

            emit(
                {
                    "type": "progress",
                    "phase": "saving",
                    "current_step": 1,
                    "total_steps": 1,
                    "percent": 96.0,
                    "message": "Saving…",
                }
            )

            buf = io.BytesIO()
            params_text = (
                f"Upscaled with {upscaler_name}, Scale: {scale:.2f}x, "
                f"Size: {target_w}x{target_h}, Detail: {detail_strength:.2f}"
            )
            if output_format == "png":
                out_bytes = embed_png_parameters(out_img, params_text)
            elif output_format == "jpg":
                out_img.convert("RGB").save(buf, format="JPEG", quality=jpg_quality, subsampling=0, optimize=True)
                out_bytes = buf.getvalue()
            else:
                out_img.convert("RGB").save(buf, format="WEBP", quality=jpg_quality, method=4)
                out_bytes = buf.getvalue()

            if output_path:
                out_p = Path(str(output_path))
                out_p.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = out_p.with_suffix(out_p.suffix + ".part")
                tmp_p.write_bytes(out_bytes)
                tmp_p.replace(out_p)
                result_payload: dict[str, Any] = {"output_path": str(out_p)}
            else:
                result_payload = {"image_b64": base64.b64encode(out_bytes).decode("ascii")}

            up_elapsed = round(time.perf_counter() - t_up_start, 2)
            diag = {
                "input_width": src_w,
                "input_height": src_h,
                "target_width": target_w,
                "target_height": target_h,
                "device": up_stats.get("device", ""),
                "dtype": up_stats.get("dtype", ""),
                "model_device": up_stats.get("model_device", ""),
                "model_dtype": up_stats.get("model_dtype", ""),
                "model_cached": bool(up_stats.get("model_cached", False)),
                "cache_hit": bool(up_stats.get("cache_hit", False)),
                "model_path": str(up_stats.get("model_path", "") or ""),
                "model_file": str(up_stats.get("model_file", "") or ""),
                "model_arch": str(up_stats.get("model_arch", "") or ""),
                "tile_size": tile_size,
                "tile_overlap": tile_overlap,
                "tiles": int(up_stats.get("tiles", 0) or 0),
                "tile_batch": int(up_stats.get("tile_batch", 1) or 1),
                "batched_tile_calls": int(up_stats.get("batched_calls", 0) or 0),
                "single_tile_calls": int(up_stats.get("single_calls", 0) or 0),
                "max_tile_chunk": int(up_stats.get("max_chunk", 1) or 1),
                "tile_oom_fallback": bool(up_stats.get("oom_fallback", False)),
                "pipeline_offloaded": bool(pipeline_offloaded),
                "free_vram_gb": up_stats.get("free_vram_gb", round(free_vram / (1024 ** 3), 2)),
                "total_vram_gb": up_stats.get("total_vram_gb", round(total_vram / (1024 ** 3), 2)),
                "detail_tile_batch": int(detail_batch_used),
                "worker_elapsed_sec": up_elapsed,
            }
            print(
                "[native_worker] upscale "
                f"in={src_w}x{src_h} target={target_w}x{target_h} out={out_img.width}x{out_img.height} "
                f"model={upscaler_name} model_file={diag['model_file'] or '-'} model_path={diag['model_path'] or '-'} "
                f"arch={diag['model_arch'] or '-'} scale={scale:.2f} device={diag['device']} dtype={diag['dtype']} "
                f"model_device={diag['model_device']} tile_batch={diag['tile_batch']} tiles={diag['tiles']} "
                f"batched_calls={diag['batched_tile_calls']} single_calls={diag['single_tile_calls']} "
                f"cache_hit={diag['cache_hit']} free_vram_gb={diag['free_vram_gb']} "
                f"detail={detail_strength:.2f} elapsed={up_elapsed:.2f}s",
                file=sys.stderr,
                flush=True,
            )
            result_payload.update(
                {
                    "diagnostics": diag,
                    "source_width": src_w,
                    "source_height": src_h,
                    "output_width": out_img.width,
                    "output_height": out_img.height,
                    "upscaler_model": upscaler_name,
                    "scale": scale,
                    "detail_strength": detail_strength,
                    "used_detail": used_detail,
                    "detail_checkpoint": Path(self.loaded_checkpoint).name if (used_detail and self.loaded_checkpoint) else "",
                    "warning": detail_warning,
                    "output_format": output_format,
                    "size_bytes": len(out_bytes),
                    "parameters_text": params_text,
                }
            )
            return result_payload
        except Exception:
            had_up_error = True
            raise
        finally:
            src_img = None
            up_img = None
            out_img = None
            self._restore_pipeline_after_upscaler(pipeline_offloaded)
            self._restore_vae_dtype()
            self._release_cuda_memory(
                full=(had_up_error or pipeline_offloaded or not should_skip_full_cuda_flush(total_vram))
            )

    def serve_forever(self) -> None:
        emit({"type": "ready", "vram": _vram_stats_mb()})
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError as exc:
                emit({"type": "error", "error": f"Invalid JSON: {exc}"})
                continue

            req_id = msg.get("id")
            cmd = msg.get("cmd")
            try:
                if cmd == "ping":
                    emit({"type": "response", "id": req_id, "ok": True, "vram": _vram_stats_mb()})
                elif cmd == "status":
                    emit(
                        {
                            "type": "response",
                            "id": req_id,
                            "ok": True,
                            "loaded_checkpoint": self.loaded_checkpoint,
                            "loaded_vae": self.loaded_vae,
                            "loaded_modules": self.loaded_modules,
                            "arch": self.arch,
                            "unet_compiled": self.unet_compiled,
                            "compile_used_ever": self.compile_used_ever,
                            "vram": _vram_stats_mb(),
                        }
                    )
                elif cmd == "load":
                    self._ensure_loaded(
                        msg["checkpoint_path"],
                        vae_path=msg.get("vae_path"),
                        module_paths=msg.get("module_paths") or [],
                    )
                    emit(
                        {
                            "type": "response",
                            "id": req_id,
                            "ok": True,
                            "loaded_checkpoint": self.loaded_checkpoint,
                            "arch": self.arch,
                            "vram": _vram_stats_mb(),
                        }
                    )
                elif cmd == "txt2img":
                    res = self.handle_txt2img(msg)
                    emit({"type": "response", "id": req_id, "ok": True, "result": res, "compile_used_ever": self.compile_used_ever, "vram": _vram_stats_mb()})
                elif cmd == "hires_fix":
                    res = self.handle_hires_fix(msg)
                    emit({"type": "response", "id": req_id, "ok": True, "result": res, "compile_used_ever": self.compile_used_ever, "vram": _vram_stats_mb()})
                elif cmd == "upscale":
                    res = self.handle_upscale(msg)
                    emit({"type": "response", "id": req_id, "ok": True, "result": res, "compile_used_ever": self.compile_used_ever, "vram": _vram_stats_mb()})
                elif cmd == "unload":
                    self._unload()
                    emit({"type": "response", "id": req_id, "ok": True, "unloaded": True, "vram": _vram_stats_mb()})
                elif cmd == "shutdown":
                    self._unload()
                    emit({"type": "response", "id": req_id, "ok": True, "shutdown": True})
                    break
                else:
                    emit({"type": "response", "id": req_id, "ok": False, "error": f"Unknown command: {cmd}"})
            except GenerationCancelled as exc:
                err_msg = str(exc)
                exc.__traceback__ = None
                self._clear_cancel()
                self._restore_vae_dtype()
                self._release_cuda_memory(full=True)
                emit({"type": "response", "id": req_id, "ok": False, "cancelled": True, "error": err_msg})
            except Exception as exc:
                err_msg = f"{exc}"
                tb = traceback.format_exc(limit=8)
                exc.__traceback__ = None
                is_oom = "out of memory" in err_msg.lower()
                if cmd == "load" and is_oom:
                    self._unload()
                else:
                    self._restore_vae_dtype()
                    self._release_cuda_memory(full=True)
                emit({"type": "response", "id": req_id, "ok": False, "error": err_msg, "traceback": tb})


def main() -> None:
    parser = argparse.ArgumentParser(description="Plinth Native inference worker")
    parser.add_argument("--cancel-flag", required=True, help="Path to cancel flag file")
    args = parser.parse_args()
    try:
        from app.services.lora_key_compat import format_runtime_versions
        print(f"[native_worker] Runtime versions: {format_runtime_versions()}", file=sys.stderr, flush=True)
    except Exception:
        pass
    worker = NativeWorker(cancel_flag_path=args.cancel_flag)
    worker.serve_forever()


if __name__ == "__main__":
    main()
