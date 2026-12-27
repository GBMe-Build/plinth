"""Regression & zero-quality-loss parity tests for the 6 Plinth speedups."""

from __future__ import annotations

import base64
import io
import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.gallery_store import GalleryStore, gallery_store
from app.services.native_prompt import build_a1111_parameters, embed_png_parameters
from app.services.native_worker import (
    NativeWorker,
    _SPANDREL_CACHE,
    _rgb_pixel_to_lab,
    _upscale_image,
    evict_spandrel_cache,
    recommended_detail_tile_batch,
    recommended_spandrel_tile_batch,
    recommended_txt2img_batch_size,
    run_tiled_upscale,
    should_cache_spandrel_upscaler,
    should_keep_pipeline_resident_for_upscaler,
    should_skip_full_cuda_flush,
)


def _make_rich_test_image(w: int = 160, h: int = 128) -> Image.Image:
    """Deterministic textured RGB test image with gradients, edges, and fine patterns."""
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            r = int((x * 255) / max(1, w - 1))
            g = int((y * 255) / max(1, h - 1))
            b = int(127.5 + 127.5 * math.sin(x * 0.25) * math.cos(y * 0.2))
            if (x // 16 + y // 16) % 2 == 0:
                r = min(255, r + 24)
            px[x, y] = (r, g, b)
    return img


def _compute_ssim_and_delta_e(img_a: Image.Image, img_b: Image.Image) -> tuple[float, float]:
    """Compute SSIM and mean CIE76 LAB Delta-E between two RGB PIL images (pure Python, no numpy required)."""
    assert img_a.size == img_b.size
    ba = img_a.convert("RGB").tobytes()
    bb = img_b.convert("RGB").tobytes()
    n = len(ba) // 3
    ya: list[float] = []
    yb: list[float] = []
    de_sum = 0.0
    for i in range(0, len(ba), 3):
        ra, ga, bca = ba[i], ba[i + 1], ba[i + 2]
        rb, gb, bcb = bb[i], bb[i + 1], bb[i + 2]
        ya.append(0.299 * ra + 0.587 * ga + 0.114 * bca)
        yb.append(0.299 * rb + 0.587 * gb + 0.114 * bcb)
        if ra != rb or ga != gb or bca != bcb:
            la, aa, ba_c = _rgb_pixel_to_lab(ra, ga, bca)
            lb, ab, bb_c = _rgb_pixel_to_lab(rb, gb, bcb)
            de_sum += math.sqrt((la - lb) ** 2 + (aa - ab) ** 2 + (ba_c - bb_c) ** 2)

    mu_a = sum(ya) / n
    mu_b = sum(yb) / n
    var_a = sum((v - mu_a) ** 2 for v in ya) / n
    var_b = sum((v - mu_b) ** 2 for v in yb) / n
    cov = sum((va - mu_a) * (vb - mu_b) for va, vb in zip(ya, yb)) / n
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return float(ssim), float(de_sum / n)


# ---------------------------------------------------------------------------
# 1. VRAM-tier helper decisions (48GB L40S vs 12-24GB vs CPU)
# ---------------------------------------------------------------------------


def test_vram_tier_helpers_l40s_vs_consumer_gpus() -> None:
    gb = 1024**3
    # L40S 48GB with 32GB free
    assert should_keep_pipeline_resident_for_upscaler(32 * gb, 48 * gb) is True
    assert should_cache_spandrel_upscaler(48 * gb) is True
    assert should_skip_full_cuda_flush(48 * gb) is False  # full release restored on 48GB too
    assert recommended_spandrel_tile_batch(32 * gb, 48 * gb, tile_size=512) >= 4
    assert recommended_detail_tile_batch(32 * gb, 48 * gb) >= 2
    assert recommended_txt2img_batch_size(32 * gb, 48 * gb, enable_hr=False) == 4
    assert recommended_txt2img_batch_size(32 * gb, 48 * gb, enable_hr=True) == 2

    # L40S 48GB when free VRAM is tight (< 8GB) -> offload safely
    assert should_keep_pipeline_resident_for_upscaler(4 * gb, 48 * gb) is False
    assert recommended_txt2img_batch_size(4 * gb, 48 * gb, enable_hr=False) == 1

    # 24GB GPU (3090 / 4090)
    assert should_keep_pipeline_resident_for_upscaler(14 * gb, 24 * gb) is False
    assert should_cache_spandrel_upscaler(24 * gb) is False
    assert should_skip_full_cuda_flush(24 * gb) is False
    assert recommended_spandrel_tile_batch(14 * gb, 24 * gb, tile_size=512) == 2
    assert recommended_txt2img_batch_size(14 * gb, 24 * gb, enable_hr=True) == 1

    # 12GB GPU
    assert should_keep_pipeline_resident_for_upscaler(8 * gb, 12 * gb) is False
    assert recommended_spandrel_tile_batch(8 * gb, 12 * gb, tile_size=512) == 1
    assert recommended_detail_tile_batch(8 * gb, 12 * gb) == 1
    assert recommended_txt2img_batch_size(8 * gb, 12 * gb, enable_hr=False) == 1

    # CPU / unknown
    assert should_keep_pipeline_resident_for_upscaler(0, 0) is False
    assert recommended_spandrel_tile_batch(0, 0) == 1
    assert recommended_txt2img_batch_size(0, 0) == 1


# ---------------------------------------------------------------------------
# 2. Batched vs Unbatched Tiled Upscale Parity (SSIM >= 0.999, LAB dE < 0.2)
# ---------------------------------------------------------------------------


def test_batched_vs_unbatched_tiled_upscale_parity_and_oom_fallback() -> None:
    src = _make_rich_test_image(180, 140)
    batch_calls: list[int] = []

    def single_2x(crop: Image.Image) -> Image.Image:
        return crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.BICUBIC)

    def batch_2x(crops: list[Image.Image]) -> list[Image.Image]:
        batch_calls.append(len(crops))
        return [single_2x(c) for c in crops]

    unbatched, s1 = run_tiled_upscale(src, single_2x, tile_size=64, tile_overlap=16, batch_size=1)
    batched, s2 = run_tiled_upscale(
        src, single_2x, tile_size=64, tile_overlap=16, tile_batch_fn=batch_2x, batch_size=4
    )
    assert s1 == pytest.approx(2.0) and s2 == pytest.approx(2.0)
    assert any(n > 1 for n in batch_calls), f"Expected batched calls, got {batch_calls}"

    ssim, delta_e = _compute_ssim_and_delta_e(unbatched, batched)
    assert ssim >= 0.999, f"SSIM too low: {ssim}"
    assert delta_e < 0.2, f"Mean LAB Delta-E too high: {delta_e}"

    # Verify OOM fallback in run_tiled_upscale drops cleanly to batch 1 and still matches parity
    oom_triggered = {"count": 0}

    def oom_batch_2x(crops: list[Image.Image]) -> list[Image.Image]:
        oom_triggered["count"] += 1
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    recovered, _ = run_tiled_upscale(
        src, single_2x, tile_size=64, tile_overlap=16, tile_batch_fn=oom_batch_2x, batch_size=4
    )
    assert oom_triggered["count"] == 1, "Should stop attempting batches after first OOM"
    ssim_rec, de_rec = _compute_ssim_and_delta_e(unbatched, recovered)
    assert ssim_rec >= 0.999 and de_rec < 0.2


# ---------------------------------------------------------------------------
# 3. Residency on 48GB + OOM offload retry + Spandrel GPU cache hit/evict
# ---------------------------------------------------------------------------


class _FakePipe:
    def __init__(self, device: str = "cuda:0") -> None:
        self.device = device
        self.moves: list[str] = []
        self.unet = types.SimpleNamespace(to=lambda **kw: kw)
        self.vae = types.SimpleNamespace(to=lambda **kw: kw, config=types.SimpleNamespace(force_upcast=False))
        self.scheduler = None

    def to(self, dev: str) -> "_FakePipe":
        self.device = dev
        self.moves.append(str(dev))
        return self


def _make_fake_cuda_torch(free_gb: int, total_gb: int) -> types.ModuleType:
    gb = 1024**3
    mod = types.ModuleType("torch")
    mod.float16 = "fp16"
    mod.float32 = "fp32"
    mod.bfloat16 = "bf16"
    mod.channels_last = "channels_last"
    mod.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=lambda: (free_gb * gb, total_gb * gb),
        is_bf16_supported=lambda: True,
        synchronize=lambda: None,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
    )
    return mod


def test_48gb_upscale_keeps_pipeline_resident_and_oom_retries_with_offload(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _make_fake_cuda_torch(free_gb=30, total_gb=48)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    worker = NativeWorker(cancel_flag_path="")
    pipe = _FakePipe("cuda:0")
    worker.pipe = pipe
    worker.img2img_pipe = pipe

    src_buf = io.BytesIO()
    _make_rich_test_image(32, 32).save(src_buf, format="PNG")
    src_b64 = base64.b64encode(src_buf.getvalue()).decode("ascii")

    # Case A: healthy 48GB run -> pipeline stays on CUDA (zero moves!)
    def spy_ok(img, name, tw, th, dirs, **kw):
        assert pipe.moves == [], "48GB run with 30GB free should NOT offload pipeline"
        return img.resize((tw, th), Image.Resampling.LANCZOS)

    monkeypatch.setattr("app.services.native_worker._upscale_image", spy_ok)
    res = worker.handle_upscale({"image_b64": src_b64, "upscaler_model": "Lanczos", "scale": 2.0})
    assert res["output_width"] == 64 and pipe.moves == []

    # Case B: first call raises CUDA OOM -> offloads pipeline, retries with batch=1 & cache_model=False, restores pipeline
    calls: list[dict[str, Any]] = []

    def spy_oom_then_ok(img, name, tw, th, dirs, **kw):
        calls.append({"moves": list(pipe.moves), "kw": dict(kw)})
        if len(calls) == 1:
            raise RuntimeError("Upscaler failed: CUDA out of memory")
        return img.resize((tw, th), Image.Resampling.LANCZOS)

    monkeypatch.setattr("app.services.native_worker._upscale_image", spy_oom_then_ok)
    res2 = worker.handle_upscale({"image_b64": src_b64, "upscaler_model": "Lanczos", "scale": 2.0})
    assert res2["output_width"] == 64
    assert len(calls) == 2
    assert calls[0]["moves"] == []
    assert calls[1]["moves"] == ["cpu"]
    assert calls[1]["kw"]["tile_batch_size"] == 1
    assert calls[1]["kw"]["cache_model"] is False
    assert pipe.moves == ["cpu", "cuda"]


def test_spandrel_cache_hit_and_eviction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evict_spandrel_cache()
    m1 = tmp_path / "ModelA.safetensors"
    m2 = tmp_path / "ModelB.safetensors"
    m1.write_bytes(b"fake-model-a")
    m2.write_bytes(b"fake-model-b")

    load_counts = {"count": 0}
    to_calls: list[tuple[str, Any]] = []

    # Minimal pure-Python fake numpy + torch + spandrel so this runs fast without numpy installed
    class _FakeImgWrap:
        def __init__(self, imgs: list[Image.Image]) -> None:
            self.imgs = imgs
            self.shape = (len(imgs),)

        def __truediv__(self, other: float) -> "_FakeImgWrap":
            return self

        def __mul__(self, other: float) -> "_FakeImgWrap":
            return self

        def round(self) -> "_FakeImgWrap":
            return self

        def astype(self, _dt: Any) -> "_FakeImgWrap":
            return self

        def permute(self, *dims: int) -> "_FakeImgWrap":
            return self

        def unsqueeze(self, dim: int) -> "_FakeImgWrap":
            return self

        def squeeze(self, dim: int) -> "_FakeImgWrap":
            return self

        def to(self, **kw: Any) -> "_FakeImgWrap":
            return self

        def float(self) -> "_FakeImgWrap":
            return self

        def clamp(self, lo: float, hi: float) -> "_FakeImgWrap":
            return self

        def cpu(self) -> "_FakeImgWrap":
            return self

        def numpy(self) -> "_FakeImgWrap":
            return self

        def __getitem__(self, idx: int) -> "_FakeImgWrap":
            return _FakeImgWrap([self.imgs[idx]])

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = "float32"  # type: ignore[attr-defined]
    fake_np.uint8 = "uint8"  # type: ignore[attr-defined]
    fake_np.asarray = lambda im, dtype=None: _FakeImgWrap([im])  # type: ignore[attr-defined]
    fake_np.stack = lambda items, axis=0: _FakeImgWrap([it.imgs[0] for it in items])  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setattr(
        Image,
        "fromarray",
        lambda obj, mode=None: obj.imgs[0] if isinstance(obj, _FakeImgWrap) else obj,
    )

    class _FakeModelDesc:
        supports_bfloat16 = True

        def __init__(self, tag: str) -> None:
            self.tag = tag

        def to(self, device: Any = None, dtype: Any = None) -> "_FakeModelDesc":
            to_calls.append((self.tag, device))
            return self

        def eval(self) -> "_FakeModelDesc":
            return self

        def __call__(self, tensor: _FakeImgWrap) -> _FakeImgWrap:
            return _FakeImgWrap([im.resize((im.width * 2, im.height * 2), Image.Resampling.NEAREST) for im in tensor.imgs])

    fake_spandrel = types.ModuleType("spandrel")

    class _Loader:
        def load_from_file(self, path: str) -> _FakeModelDesc:
            load_counts["count"] += 1
            return _FakeModelDesc(Path(path).stem)

    fake_spandrel.ModelLoader = _Loader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spandrel", fake_spandrel)

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    fake_torch = _make_fake_cuda_torch(free_gb=30, total_gb=48)
    fake_torch.from_numpy = lambda arr: arr  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: _NoGrad()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # Also force pure-Python path inside run_tiled_upscale by passing tile_size=64 on 64x64 image
    # and stubbing run_tiled_upscale to invoke tile_batch_fn directly without numpy array math.
    orig_run_tiled = run_tiled_upscale

    def _spy_run_tiled(img, tile_fn, *, tile_batch_fn=None, batch_size=1, **kw):
        assert tile_batch_fn is not None and batch_size >= 4
        out = tile_batch_fn([img, img])[0]
        return out, 2.0

    monkeypatch.setattr("app.services.native_worker.run_tiled_upscale", _spy_run_tiled)
    assert orig_run_tiled is not None

    src = _make_rich_test_image(64, 64)
    # First call loads ModelA and caches it
    out1 = _upscale_image(src, "ModelA", 128, 128, [tmp_path], tile_size=64, tile_overlap=8)
    assert out1.size == (128, 128) and load_counts["count"] == 1
    assert _SPANDREL_CACHE["model_desc"] is not None

    # Second call with same model -> cache HIT (load_counts stays 1)
    out2 = _upscale_image(src, "ModelA", 128, 128, [tmp_path], tile_size=64, tile_overlap=8)
    assert out2.size == (128, 128) and load_counts["count"] == 1

    # Switching to ModelB -> evicts ModelA (moved to cpu) and loads ModelB
    out3 = _upscale_image(src, "ModelB", 128, 128, [tmp_path], tile_size=64, tile_overlap=8)
    assert out3.size == (128, 128) and load_counts["count"] == 2
    assert ("ModelA", "cpu") in to_calls

    # Explicit eviction clears cache and moves ModelB to cpu
    evict_spandrel_cache()
    assert _SPANDREL_CACHE["model_desc"] is None
    assert ("ModelB", "cpu") in to_calls


# ---------------------------------------------------------------------------
# 4. LoRA fuse_lora / unfuse_lora lifecycle & safe unfused fallback
# ---------------------------------------------------------------------------


def test_lora_fuse_unfuse_lifecycle_and_unfused_fallback(tmp_path: Path) -> None:
    l1 = tmp_path / "style_a.safetensors"
    l2 = tmp_path / "style_b.safetensors"
    l1.write_bytes(b"a")
    l2.write_bytes(b"b")

    events: list[tuple[str, Any]] = []
    fail_fuse = {"flag": False}

    class _FakeLoraPipe:
        def load_lora_weights(self, folder: str, weight_name: str, adapter_name: str) -> None:
            events.append(("load", adapter_name))

        def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
            events.append(("set", (list(names), list(adapter_weights))))

        def fuse_lora(self) -> None:
            if fail_fuse["flag"]:
                raise RuntimeError("unsupported LoRA adapter type for fusing")
            events.append(("fuse", None))

        def unfuse_lora(self) -> None:
            events.append(("unfuse", None))

        def delete_adapters(self, names: list[str]) -> None:
            events.append(("delete", list(names)))

        def unload_lora_weights(self) -> None:
            events.append(("unload", None))

        def to(self, dev: str) -> "_FakeLoraPipe":
            return self

    worker = NativeWorker(cancel_flag_path="")
    worker.pipe = _FakeLoraPipe()

    # Load LoRA A -> fuses
    worker._sync_loras([{"name": "style_a", "path": str(l1), "weight": 0.8}])
    assert worker.loras_fused is True
    assert [e[0] for e in events] == ["load", "set", "fuse"]

    # Same LoRA + weight -> no-op
    events.clear()
    worker._sync_loras([{"name": "style_a", "path": str(l1), "weight": 0.8}])
    assert events == [] and worker.loras_fused is True

    # Change weight only -> unfuses first, updates set_adapters without reload, re-fuses
    worker._sync_loras([{"name": "style_a", "path": str(l1), "weight": 0.5}])
    assert [e[0] for e in events] == ["unfuse", "set", "fuse"]
    assert worker.loras_fused is True

    # Switch to LoRA B -> unfuses, deletes/unloads A, loads B, sets, fuses
    events.clear()
    worker._sync_loras([{"name": "style_b", "path": str(l2), "weight": 1.0}])
    assert [e[0] for e in events] == ["unfuse", "delete", "unload", "load", "set", "fuse"]
    assert worker.loras_fused is True

    # Clear LoRAs -> unfuses, deletes, unloads, loras_fused is False
    events.clear()
    worker._sync_loras([])
    assert [e[0] for e in events] == ["unfuse", "delete", "unload"]
    assert worker.loras_fused is False

    # Unfused fallback when fuse_lora raises
    events.clear()
    fail_fuse["flag"] = True
    worker._sync_loras([{"name": "style_a", "path": str(l1), "weight": 0.7}])
    assert [e[0] for e in events] == ["load", "set"]
    assert worker.loras_fused is False

    # Unload cleans up cleanly
    worker._unload()
    assert worker.loras_fused is False


# ---------------------------------------------------------------------------
# 5. Multi-image GPU batching seed determinism & OOM fallback
# ---------------------------------------------------------------------------


def test_txt2img_batched_seed_determinism_and_vram_gated_flush(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "pony_test.safetensors"
    ckpt.write_bytes(b"ckpt")

    class _FakeGen:
        def __init__(self, device: str = "cuda") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> "_FakeGen":
            self.seed = int(seed)
            return self

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    fake_torch = _make_fake_cuda_torch(free_gb=32, total_gb=48)
    fake_torch.Generator = _FakeGen  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: _NoGrad()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    pipe_calls: list[dict[str, Any]] = []

    class _BatchPipe:
        scheduler = None

        def __call__(self, **kw: Any) -> Any:
            gens = kw["generator"]
            if not isinstance(gens, list):
                gens = [gens]
            pipe_calls.append(
                {
                    "num_images_per_prompt": kw.get("num_images_per_prompt", 1),
                    "seeds": [g.seed for g in gens],
                }
            )
            imgs = [Image.new("RGB", (64, 64), (g.seed % 255, 100, 150)) for g in gens]
            return types.SimpleNamespace(images=imgs)

    flush_calls: list[bool] = []
    worker = NativeWorker(cancel_flag_path="")
    worker.pipe = _BatchPipe()
    worker.img2img_pipe = worker.pipe
    worker.arch = "sdxl"
    worker.loaded_checkpoint = str(ckpt.resolve())
    monkeypatch.setattr(worker, "_ensure_loaded", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "_sync_loras", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "_encode_prompts", lambda *a, **kw: {"prompt": "test"})
    monkeypatch.setattr("app.services.native_worker._build_scheduler", lambda pipe, s, sc: None)
    monkeypatch.setattr(worker, "_release_cuda_memory", lambda full=False: flush_calls.append(bool(full)))

    res = worker.handle_txt2img(
        {
            "checkpoint_path": str(ckpt),
            "prompt": "test portrait",
            "width": 832,
            "height": 1152,
            "steps": 4,
            "seed": 1000,
            "n_iter": 4,
            "enable_hr": False,
        }
    )
    # On 48GB with 32GB free, n_iter=4 runs in ONE single GPU batch of 4!
    assert len(pipe_calls) == 1
    assert pipe_calls[0]["num_images_per_prompt"] == 4
    assert pipe_calls[0]["seeds"] == [1000, 1001, 1002, 1003]
    assert res["all_seeds"] == [1000, 1001, 1002, 1003]
    assert len(res["images"]) == 4
    # Full CUDA flush is restored after every generation, including on 48GB
    assert flush_calls[-1] is True

    # Check each returned image pixel matches its exact deterministic seed
    for i, b64 in enumerate(res["images"]):
        im = Image.open(io.BytesIO(base64.b64decode(b64)))
        assert im.getpixel((0, 0))[0] == (1000 + i) % 255
        assert f"Seed: {1000 + i}" in im.info.get("parameters", "")


# ---------------------------------------------------------------------------
# 6. Lossless compress_level=1 PNG + Gallery WebP Thumbnails (store + API)
# ---------------------------------------------------------------------------


def test_fast_png_is_100pct_lossless_and_preserves_metadata() -> None:
    src = _make_rich_test_image(128, 96)
    params = build_a1111_parameters(
        prompt="masterpiece, portrait",
        negative_prompt="blurry",
        steps=24,
        sampler="Euler a",
        scheduler="Automatic",
        cfg_scale=3.0,
        seed=12345,
        width=128,
        height=96,
        model="test_ckpt",
    )
    fast_bytes = embed_png_parameters(src, params)
    decoded = Image.open(io.BytesIO(fast_bytes))
    assert decoded.tobytes() == src.convert("RGB").tobytes(), "PNG must be 100% lossless pixel-identical"
    assert decoded.info.get("parameters") == params


def test_gallery_webp_thumbnail_generation_caching_api_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    store = GalleryStore()
    img = _make_rich_test_image(832, 1152)
    png_bytes = embed_png_parameters(img, "test prompt")
    item = store.save_item(image_bytes=png_bytes, recipe={"seed": 77, "width": 832, "height": 1152})

    assert item["thumb_url"] == f"/api/gallery/thumb/{item['filename']}"
    assert item["url"] == f"/api/gallery/file/{item['filename']}"

    # HTTP endpoint serves WebP thumbnail while /api/gallery/file serves full lossless PNG
    client = TestClient(app)
    r_thumb = client.get(item["thumb_url"])
    assert r_thumb.status_code == 200
    assert r_thumb.headers["content-type"].startswith("image/webp")
    with Image.open(io.BytesIO(r_thumb.content)) as th:
        assert th.format == "WEBP"
        assert max(th.size) <= 384

    r_full = client.get(item["url"])
    assert r_full.status_code == 200
    assert r_full.headers["content-type"].startswith("image/png")
    with Image.open(io.BytesIO(r_full.content)) as full_im:
        assert full_im.size == (832, 1152)

    assert client.get("/api/gallery/thumb/nonexistent.png").status_code == 404

    # Second call hits disk cache without regenerating
    t1 = store.get_thumb_path(item["filename"])
    assert t1 is not None and t1.is_file()
    mtime1 = t1.stat().st_mtime_ns
    t2 = store.get_thumb_path(item["filename"])
    assert t2 == t1 and t2.stat().st_mtime_ns == mtime1

    # Path traversal rejected
    assert store.get_thumb_path("../escape.png") is None

    # Deleting item removes both full PNG and cached WebP thumbnail
    assert gallery_store.delete_item(item["id"]) is True
    assert not t1.exists()


# ---------------------------------------------------------------------------
# 7. Opt-in torch_compile default-off wiring & toggle reset
# ---------------------------------------------------------------------------


def test_torch_compile_default_off_and_toggle_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    compile_calls: list[tuple[Any, str, Any]] = []
    dynamo_resets: list[bool] = []

    def fake_compile(mod: Any, mode: str = "default", dynamic: Any = None) -> Any:
        compile_calls.append((mod, mode, dynamic))
        return types.SimpleNamespace(is_compiled=True, wrapped=mod)

    fake_torch = _make_fake_cuda_torch(free_gb=32, total_gb=48)
    fake_torch.compile = fake_compile  # type: ignore[attr-defined]
    fake_torch._dynamo = types.SimpleNamespace(reset=lambda: dynamo_resets.append(True))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    worker = NativeWorker(cancel_flag_path="")
    orig_unet = types.SimpleNamespace(name="eager_unet")
    worker.pipe = types.SimpleNamespace(unet=orig_unet, to=lambda d: None)
    worker.img2img_pipe = types.SimpleNamespace(unet=orig_unet)

    # Default off -> no compile
    worker._sync_torch_compile(False)
    assert worker.unet_compiled is False
    assert worker.pipe.unet is orig_unet
    assert compile_calls == []

    # Opt-in True -> compiles pipe.unet with mode="default", dynamic=True (no CUDA graphs)
    # and keeps img2img_pipe.unet eager so Hires Fix / Face Detailer shape changes never stall
    worker._sync_torch_compile(True)
    assert worker.unet_compiled is True
    assert getattr(worker.pipe.unet, "is_compiled", False) is True
    assert worker.img2img_pipe.unet is orig_unet
    assert len(compile_calls) == 1 and compile_calls[0][1] == "default" and compile_calls[0][2] is True

    # Toggle off -> restores original eager UNet and resets dynamo cache cleanly
    worker._sync_torch_compile(False)
    assert worker.unet_compiled is False
    assert worker.pipe.unet is orig_unet
    assert worker.img2img_pipe.unet is orig_unet
    assert len(dynamo_resets) == 1


# ---------------------------------------------------------------------------
# L40S CUDA OOM reliability regressions (13 GiB allocation / 33 GiB in use)
# ---------------------------------------------------------------------------


def test_full_cuda_release_never_skipped_on_any_gpu() -> None:
    gb = 1024**3
    for total in (0, 8, 12, 16, 24, 48, 80):
        assert should_skip_full_cuda_flush(total * gb) is False


def test_channels_last_not_applied_to_vae_and_slicing_enabled() -> None:
    import inspect

    src = inspect.getsource(NativeWorker._ensure_loaded)
    assert 'for _comp_name in ("unet", "vae")' not in src
    assert "contiguous_format" in src
    assert "enable_slicing" in src


class _GuardVAE:
    def __init__(self, fail_until_tiled: bool = True) -> None:
        self.use_tiling = False
        self.use_slicing = False
        self.fail_until_tiled = fail_until_tiled
        self.decode_calls: list[bool] = []
        self.encode_calls: list[bool] = []

    def enable_tiling(self) -> None:
        self.use_tiling = True

    def disable_tiling(self) -> None:
        self.use_tiling = False

    def decode(self, z: Any, *a: Any, **k: Any) -> Any:
        self.decode_calls.append(self.use_tiling)
        if self.fail_until_tiled and not self.use_tiling:
            raise RuntimeError("CUDA out of memory. Tried to allocate 13.00 GiB.")
        return ("decoded", z)

    def encode(self, x: Any, *a: Any, **k: Any) -> Any:
        self.encode_calls.append(self.use_tiling)
        if self.fail_until_tiled and not self.use_tiling:
            raise RuntimeError("CUDA out of memory. Tried to allocate 13.00 GiB.")
        return ("encoded", x)


def test_vae_oom_guard_retries_tiled_and_restores_state() -> None:
    worker = NativeWorker(cancel_flag_path="")
    vae = _GuardVAE()
    worker._install_vae_oom_guard(vae)
    assert vae.decode("z") == ("decoded", "z")
    assert vae.decode_calls == [False, True]
    assert vae.use_tiling is False, "tiling must be restored after the OOM retry"
    assert vae.encode("x") == ("encoded", "x")
    assert vae.encode_calls == [False, True]
    assert vae.use_tiling is False
    guarded = vae.decode
    worker._install_vae_oom_guard(vae)
    assert vae.decode is guarded, "guard must not wrap twice"


def test_vae_oom_guard_passes_through_non_oom_errors() -> None:
    worker = NativeWorker(cancel_flag_path="")

    class _BadVAE(_GuardVAE):
        def decode(self, z: Any, *a: Any, **k: Any) -> Any:
            self.decode_calls.append(self.use_tiling)
            raise ValueError("bad latent")

    vae = _BadVAE()
    worker._install_vae_oom_guard(vae)
    with pytest.raises(ValueError):
        vae.decode("z")
    assert vae.decode_calls == [False]


def test_vae_success_path_is_untiled() -> None:
    worker = NativeWorker(cancel_flag_path="")
    vae = _GuardVAE(fail_until_tiled=False)
    worker._install_vae_oom_guard(vae)
    assert vae.decode("z") == ("decoded", "z")
    assert vae.decode_calls == [False]


def test_hires_fix_runs_one_image_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-image Hires Fix must never batch several Hires-size images through the FP32 VAE."""
    ckpt = tmp_path / "pony_test.safetensors"
    ckpt.write_bytes(b"ckpt")

    class _FakeGen:
        def __init__(self, device: str = "cuda") -> None:
            self.seed = 0

        def manual_seed(self, seed: int) -> "_FakeGen":
            self.seed = int(seed)
            return self

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    fake_torch = _make_fake_cuda_torch(free_gb=32, total_gb=48)
    fake_torch.Generator = _FakeGen  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: _NoGrad()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    base_calls: list[int] = []
    hr_calls: list[dict[str, Any]] = []

    class _BasePipe:
        scheduler = None

        def __call__(self, **kw: Any) -> Any:
            gens = kw["generator"] if isinstance(kw["generator"], list) else [kw["generator"]]
            base_calls.append(len(gens))
            return types.SimpleNamespace(images=[Image.new("RGB", (832, 1152), (g.seed % 255, 10, 10)) for g in gens])

    class _HrPipe:
        scheduler = None

        def __call__(self, **kw: Any) -> Any:
            gens = kw["generator"] if isinstance(kw["generator"], list) else [kw["generator"]]
            img = kw["image"]
            hr_calls.append({"n": len(gens), "seeds": [g.seed for g in gens], "images": len(img) if isinstance(img, list) else 1})
            return types.SimpleNamespace(images=[Image.new("RGB", (1664, 2304), (g.seed % 255, 20, 20)) for g in gens])

    worker = NativeWorker(cancel_flag_path="")
    worker.pipe = _BasePipe()
    worker.img2img_pipe = _HrPipe()
    worker.arch = "sdxl"
    worker.loaded_checkpoint = str(ckpt.resolve())
    monkeypatch.setattr(worker, "_ensure_loaded", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "_sync_loras", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "_encode_prompts", lambda *a, **kw: {"prompt": "test"})
    monkeypatch.setattr("app.services.native_worker._build_scheduler", lambda pipe, s, sc: None)

    res = worker.handle_txt2img(
        {
            "checkpoint_path": str(ckpt),
            "prompt": "test",
            "width": 832,
            "height": 1152,
            "steps": 4,
            "seed": 500,
            "n_iter": 4,
            "enable_hr": True,
            "hr_scale": 2,
            "hr_upscaler": "None",
            "hr_second_pass_steps": 10,
            "denoising_strength": 0.25,
        }
    )
    assert res["all_seeds"] == [500, 501, 502, 503]
    assert len(res["images"]) == 4
    assert len(hr_calls) == 4
    assert all(c["n"] == 1 and c["images"] == 1 for c in hr_calls), hr_calls
    assert [c["seeds"][0] for c in hr_calls] == [500, 501, 502, 503]
    for i, b64 in enumerate(res["images"]):
        im = Image.open(io.BytesIO(base64.b64decode(b64)))
        assert im.size == (1664, 2304)
        assert im.getpixel((0, 0))[0] == (500 + i) % 255


def test_worker_env_enables_expandable_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services.native_engine import NativeEngineManager

    mgr = NativeEngineManager.__new__(NativeEngineManager)
    # Minimal attributes used by _build_worker_cmd
    mgr._worker_cmd_override = [sys.executable, "-c", "pass"]
    mgr._cancel_flag_path = "/tmp/plinth_cancel_test"
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    _, env = mgr._build_worker_cmd()
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    _, env = mgr._build_worker_cmd()
    assert "expandable_segments:True" in env["PYTORCH_CUDA_ALLOC_CONF"]
    assert "max_split_size_mb:128" in env["PYTORCH_CUDA_ALLOC_CONF"]


def test_start_sh_exports_expandable_segments() -> None:
    text = (Path(__file__).resolve().parents[1] / "runpod" / "start.sh").read_text()
    assert "PYTORCH_CUDA_ALLOC_CONF" in text and "expandable_segments:True" in text
