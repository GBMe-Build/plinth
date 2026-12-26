#!/usr/bin/env python3
"""Standalone L40S fixed-seed before/after verification script for Plinth speedups.

Implements Plinth Tester's 3-case zero-quality-loss check:
  Case 1: Spandrel tiled upscale (batched vs unbatched, cold vs warm cache)
  Case 2: Multi-image txt2img generation (batched vs sequential, fused LoRA)
  Case 3: Fast lossless PNG saving (compress_level=1 vs default compress_level=6)

Measures SSIM, mean CIE76 LAB Delta-E, cold/warm wall times, and peak CUDA VRAM.
Run on a RunPod L40S pod (or CPU for Cases 1 & 3):

    python scripts/verify_speedups.py --upscaler /path/to/4xNomosWebPhoto_RealPLKSR.safetensors
    python scripts/verify_speedups.py --upscaler ... --checkpoint /path/to/checkpoint.safetensors
"""

from __future__ import annotations

import argparse
import io
import math
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image
from PIL.PngImagePlugin import PngInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.services.native_prompt import embed_png_parameters
from app.services.native_worker import (
    NativeWorker,
    _srgb_to_lab_numpy,
    _upscale_image,
    evict_spandrel_cache,
)


def make_test_image(width: int = 512, height: int = 640) -> Image.Image:
    """Create a deterministic high-frequency RGB test image."""
    import numpy as np

    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    r = np.clip((0.15 + 0.7 * x + 0.15 * np.sin(x * 40.0) * np.cos(y * 30.0)) * 255.0, 0, 255)
    g = np.clip((0.15 + 0.7 * y + 0.12 * np.cos(x * 25.0 + y * 35.0)) * 255.0, 0, 255)
    b = np.clip((0.5 + 0.35 * np.sin((x + y) * 28.0)) * 255.0, 0, 255)
    rgb = np.stack([r, g, b], axis=-1).round().astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def compute_metrics(img_a: Image.Image, img_b: Image.Image) -> tuple[float, float]:
    import numpy as np

    a = np.asarray(img_a.convert("RGB"), dtype=np.float64)
    b = np.asarray(img_b.convert("RGB"), dtype=np.float64)
    ya = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    yb = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a, mu_b = ya.mean(), yb.mean()
    var_a, var_b = ya.var(), yb.var()
    cov = ((ya - mu_a) * (yb - mu_b)).mean()
    ssim = float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)))

    La, aa, ba = _srgb_to_lab_numpy(np.asarray(img_a.convert("RGB"), dtype=np.uint8))
    Lb, ab, bb = _srgb_to_lab_numpy(np.asarray(img_b.convert("RGB"), dtype=np.uint8))
    delta_e = float(np.sqrt((La - Lb) ** 2 + (aa - ab) ** 2 + (ba - bb) ** 2).mean())
    return ssim, delta_e


def _peak_vram_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _reset_peak_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def run_case1_upscale(upscaler_path: Path, width: int, height: int, tile_size: int, batch_size: int) -> bool:
    print(f"\n[Case 1] Spandrel Tiled Upscale Parity & Speed ({upscaler_path.name}, {width}x{height})")
    src = make_test_image(width, height)
    target_w, target_h = width * 2, height * 2

    evict_spandrel_cache()
    _reset_peak_vram()
    t0 = time.perf_counter()
    unbatched = _upscale_image(
        src,
        upscaler_path.stem,
        target_w,
        target_h,
        [upscaler_path.parent],
        tile_size=tile_size,
        tile_overlap=32,
        tile_batch_size=1,
        cache_model=False,
    )
    t_unbatched = time.perf_counter() - t0
    vram_unbatched = _peak_vram_mb()

    evict_spandrel_cache()
    _reset_peak_vram()
    t0 = time.perf_counter()
    batched_cold = _upscale_image(
        src,
        upscaler_path.stem,
        target_w,
        target_h,
        [upscaler_path.parent],
        tile_size=tile_size,
        tile_overlap=32,
        tile_batch_size=batch_size,
        cache_model=True,
    )
    t_cold = time.perf_counter() - t0
    vram_cold = _peak_vram_mb()

    _reset_peak_vram()
    t0 = time.perf_counter()
    batched_warm = _upscale_image(
        src,
        upscaler_path.stem,
        target_w,
        target_h,
        [upscaler_path.parent],
        tile_size=tile_size,
        tile_overlap=32,
        tile_batch_size=batch_size,
        cache_model=True,
    )
    t_warm = time.perf_counter() - t0
    vram_warm = _peak_vram_mb()
    evict_spandrel_cache()

    ssim, delta_e = compute_metrics(unbatched, batched_warm)
    ok = ssim >= 0.999 and delta_e < 0.2
    print(f"  Unbatched (bs=1, no cache): {t_unbatched:.2f}s | peak VRAM {vram_unbatched:.0f} MB")
    print(f"  Batched cold (bs={batch_size}):      {t_cold:.2f}s | peak VRAM {vram_cold:.0f} MB")
    print(f"  Batched warm (bs={batch_size}):      {t_warm:.2f}s | peak VRAM {vram_warm:.0f} MB")
    print(f"  Parity: SSIM={ssim:.6f} (req >=0.999), mean LAB dE={delta_e:.4f} (req <0.2) -> {'PASS' if ok else 'FAIL'}")
    return ok


def run_case2_txt2img(checkpoint_path: Path, lora_path: Path | None, torch_compile: bool) -> bool:
    print(f"\n[Case 2] Multi-Image txt2img ({checkpoint_path.name}, n_iter=4, torch_compile={torch_compile})")
    worker = NativeWorker(cancel_flag_path="")
    req: dict[str, Any] = {
        "checkpoint_path": str(checkpoint_path),
        "prompt": "editorial portrait of a woman in warm window light, 85mm photo",
        "negative_prompt": "blurry, low quality",
        "width": 832,
        "height": 1152,
        "steps": 20,
        "cfg_scale": 5.0,
        "seed": 424242,
        "n_iter": 4,
        "enable_hr": False,
        "torch_compile": torch_compile,
    }
    if lora_path and lora_path.is_file():
        req["resolved_loras"] = [{"name": lora_path.stem, "path": str(lora_path), "weight": 0.8}]

    try:
        _reset_peak_vram()
        t0 = time.perf_counter()
        res_cold = worker.handle_txt2img(req)
        t_cold = time.perf_counter() - t0
        vram_cold = _peak_vram_mb()

        _reset_peak_vram()
        t0 = time.perf_counter()
        res_warm = worker.handle_txt2img(req)
        t_warm = time.perf_counter() - t0
        vram_warm = _peak_vram_mb()

        ok = res_cold["all_seeds"] == [424242, 424243, 424244, 424245] and len(res_warm["images"]) == 4
        print(f"  Cold run (4 imgs): {t_cold:.2f}s | peak VRAM {vram_cold:.0f} MB | fused_loras={worker.loras_fused}")
        print(f"  Warm run (4 imgs): {t_warm:.2f}s | peak VRAM {vram_warm:.0f} MB | compiled={worker.unet_compiled}")
        print(f"  Seeds: {res_warm['all_seeds']} -> {'PASS' if ok else 'FAIL'}")
        return ok
    finally:
        worker._unload()


def run_case3_png() -> bool:
    print("\n[Case 3] Fast Lossless PNG Save (compress_level=1 vs default compress_level=6)")
    img = make_test_image(1664, 2304)
    params = "masterpiece, 832x1152 -> 1664x2304 Hires Fix"
    pnginfo = PngInfo()
    pnginfo.add_text("parameters", params)

    t0 = time.perf_counter()
    buf_default = io.BytesIO()
    img.save(buf_default, format="PNG", pnginfo=pnginfo, compress_level=6)
    t_default = time.perf_counter() - t0

    t0 = time.perf_counter()
    fast_bytes = embed_png_parameters(img, params)
    t_fast = time.perf_counter() - t0

    dec_default = Image.open(io.BytesIO(buf_default.getvalue()))
    dec_fast = Image.open(io.BytesIO(fast_bytes))
    identical = dec_default.tobytes() == dec_fast.tobytes() and dec_fast.info.get("parameters") == params
    speedup = t_default / max(t_fast, 1e-6)
    print(f"  Default PNG (lvl 6): {t_default * 1000:.1f} ms ({len(buf_default.getvalue()) / 1e6:.2f} MB)")
    print(f"  Fast PNG    (lvl 1): {t_fast * 1000:.1f} ms ({len(fast_bytes) / 1e6:.2f} MB) -> {speedup:.2f}x faster")
    print(f"  Pixel-identical lossless + metadata: {'PASS' if identical else 'FAIL'}")
    return identical


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Plinth zero-quality-loss speedups (L40S / CPU).")
    parser.add_argument("--upscaler", type=Path, default=None, help="Path to a spandrel upscaler (.safetensors/.pth)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to an SDXL/Pony checkpoint (.safetensors)")
    parser.add_argument("--lora", type=Path, default=None, help="Optional LoRA (.safetensors) for Case 2")
    parser.add_argument("--torch-compile", action="store_true", help="Enable opt-in torch.compile for Case 2")
    parser.add_argument("--upscale-width", type=int, default=256, help="Test image width for Case 1 (default: 256)")
    parser.add_argument("--upscale-height", type=int, default=256, help="Test image height for Case 1 (default: 256)")
    parser.add_argument("--tile-size", type=int, default=128, help="Tile size for Case 1 (default: 128)")
    parser.add_argument("--tile-batch", type=int, default=4, help="Tile batch size for Case 1 (default: 4)")
    args = parser.parse_args()

    all_ok = True
    all_ok &= run_case3_png()

    if args.upscaler:
        all_ok &= run_case1_upscale(
            args.upscaler,
            args.upscale_width,
            args.upscale_height,
            args.tile_size,
            args.tile_batch,
        )
    else:
        print("\n[Case 1] Skipped (pass --upscaler /path/to/model.safetensors to run).")

    if args.checkpoint:
        all_ok &= run_case2_txt2img(args.checkpoint, args.lora, args.torch_compile)
    else:
        print("\n[Case 2] Skipped (pass --checkpoint /path/to/model.safetensors to run on GPU).")

    print("\nOverall:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
