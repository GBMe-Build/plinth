"""Regression tests for Section 1 quality fixes.

1. Hires Fix PNG Info round-trip: base Size, cached Model hash, Face Detailer fields, EXIF transpose.
2. Caption identity stripping must not eat clothing/scene colors ("black dress", ...).
3. Upscale fine-detail tiles each get their own crops_coords_top_left.
"""

from __future__ import annotations

import base64
import hashlib
import io
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from app.services import native_prompt
from app.services.captions import strip_sentence_for_goal, strip_tags_for_goal
from app.services.native_prompt import build_a1111_parameters, checkpoint_autov2
from app.services.native_worker import NativeWorker
from app.services.png_info import parse_a1111_parameters

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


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


def _fake_torch(free_gb: int = 32, total_gb: int = 48) -> types.ModuleType:
    gb = 1024**3
    mod = types.ModuleType("torch")
    mod.float16 = "fp16"
    mod.float32 = "fp32"
    mod.bfloat16 = "bf16"
    mod.channels_last = "channels_last"
    mod.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=lambda: (free_gb * gb, total_gb * gb),
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=total_gb * gb),
        is_bf16_supported=lambda: True,
        synchronize=lambda: None,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
    )
    mod.Generator = _FakeGen  # type: ignore[attr-defined]
    mod.inference_mode = lambda: _NoGrad()  # type: ignore[attr-defined]
    return mod


def _png_params(b64: str) -> str:
    return Image.open(io.BytesIO(base64.b64decode(b64))).info.get("parameters", "")


def _worker(monkeypatch: pytest.MonkeyPatch, ckpt: Path, pipe: Any, hr_pipe: Any = None) -> NativeWorker:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    worker = NativeWorker(cancel_flag_path="")
    worker.pipe = pipe
    worker.img2img_pipe = hr_pipe if hr_pipe is not None else pipe
    worker.arch = "sdxl"
    worker.loaded_checkpoint = str(ckpt.resolve())
    monkeypatch.setattr(worker, "_ensure_loaded", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "_sync_loras", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "_sync_torch_compile", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "_encode_prompts", lambda *a, **kw: {"prompt": "test"})
    monkeypatch.setattr("app.services.native_worker._build_scheduler", lambda pipe, s, sc: None)
    monkeypatch.setattr(worker, "_release_cuda_memory", lambda full=False: None)
    return worker


# ---------------------------------------------------------------------------
# 1. PNG Info round-trip
# ---------------------------------------------------------------------------


def test_txt2img_hires_png_info_records_base_size_hash_and_face_detailer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "pony_test.safetensors"
    ckpt.write_bytes(b"checkpoint-bytes-for-hash")
    expected_hash = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:10]

    class _BasePipe:
        scheduler = None

        def __call__(self, **kw: Any) -> Any:
            return types.SimpleNamespace(images=[Image.new("RGB", (kw["width"], kw["height"]), (10, 20, 30))])

    class _HrPipe:
        scheduler = None

        def __call__(self, **kw: Any) -> Any:
            img = kw["image"]
            return types.SimpleNamespace(images=[Image.new("RGB", (img.width, img.height), (40, 50, 60))])

    worker = _worker(monkeypatch, ckpt, _BasePipe(), _HrPipe())
    monkeypatch.setattr(
        "app.services.native_worker._upscale_image",
        lambda img, upscaler, tw, th, dirs, **kw: img.resize((tw, th), Image.Resampling.LANCZOS),
    )

    res = worker.handle_txt2img(
        {
            "checkpoint_path": str(ckpt),
            "prompt": "portrait",
            "width": 832,
            "height": 1152,
            "steps": 4,
            "seed": 7,
            "enable_hr": True,
            "hr_scale": 2,
            "hr_upscaler": "None",
            "hr_second_pass_steps": 10,
            "denoising_strength": 0.25,
            "enable_face_detailer": True,
            "face_denoise": 0.35,
            "face_steps": 20,
            "face_padding": 40,
            "face_max_faces": 2,
        }
    )
    im = Image.open(io.BytesIO(base64.b64decode(res["images"][0])))
    assert im.size == (1664, 2304)
    params = im.info["parameters"]
    assert "Size: 832x1152" in params
    assert "1664x2304" not in params
    assert f"Model hash: {expected_hash}" in params

    parsed = parse_a1111_parameters(params)
    assert (parsed["width"], parsed["height"]) == (832, 1152)
    assert parsed["enable_hr"] is True
    assert parsed["hr_scale"] == 2.0
    assert parsed["model_hash"] == expected_hash
    assert parsed["enable_face_detailer"] is True
    assert parsed["face_denoise"] == 0.35
    assert parsed["face_steps"] == 20
    assert parsed["face_padding"] == 40
    assert parsed["face_max_faces"] == 2
    assert "Face detailer" not in parsed["extra"]


def test_txt2img_without_face_detailer_does_not_mark_it_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "m.safetensors"
    ckpt.write_bytes(b"abc")

    class _Pipe:
        scheduler = None

        def __call__(self, **kw: Any) -> Any:
            return types.SimpleNamespace(images=[Image.new("RGB", (kw["width"], kw["height"]))])

    worker = _worker(monkeypatch, ckpt, _Pipe())
    res = worker.handle_txt2img(
        {"checkpoint_path": str(ckpt), "prompt": "x", "width": 832, "height": 1152, "steps": 2, "seed": 1}
    )
    parsed = parse_a1111_parameters(_png_params(res["images"][0]))
    assert parsed["enable_face_detailer"] is False
    assert (parsed["width"], parsed["height"]) == (832, 1152)


def _jpeg_with_orientation(w: int, h: int, orientation: int) -> bytes:
    img = Image.new("RGB", (w, h), (200, 30, 30))
    exif = Image.Exif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes(), quality=95)
    return buf.getvalue()


def test_standalone_hires_fix_exif_transpose_and_base_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "ck.safetensors"
    ckpt.write_bytes(b"standalone")
    expected_hash = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:10]

    seen: dict[str, Any] = {}

    class _HrPipe:
        scheduler = None

        def __call__(self, **kw: Any) -> Any:
            seen["input_size"] = kw["image"].size
            return types.SimpleNamespace(images=[kw["image"].copy()])

    worker = _worker(monkeypatch, ckpt, _HrPipe())

    def _spy_upscale(img: Image.Image, upscaler: str, tw: int, th: int, dirs: Any, **kw: Any) -> Image.Image:
        seen["src_size"] = img.size
        return img.resize((tw, th), Image.Resampling.LANCZOS)

    monkeypatch.setattr("app.services.native_worker._upscale_image", _spy_upscale)

    # Stored as 1152x832 with EXIF orientation 6 (rotate 90 CW) -> displayed 832x1152.
    raw = _jpeg_with_orientation(1152, 832, 6)
    assert Image.open(io.BytesIO(raw)).size == (1152, 832)

    res = worker.handle_hires_fix(
        {
            "checkpoint_path": str(ckpt),
            "image_b64": base64.b64encode(raw).decode("ascii"),
            "prompt": "x",
            "hr_scale": 2,
            "hr_upscaler": "None",
            "steps": 4,
            "seed": 3,
        }
    )
    assert seen["src_size"] == (832, 1152), "EXIF orientation must be applied before Hires Fix"
    parsed = parse_a1111_parameters(res["infotexts"][0])
    assert (parsed["width"], parsed["height"]) == (832, 1152)
    assert parsed["enable_hr"] is True
    assert parsed["hr_scale"] == 2.0
    assert parsed["model_hash"] == expected_hash
    assert "Size: 1664x2304" not in res["infotexts"][0]


def test_face_detailer_legacy_metadata_without_padding_parses() -> None:
    text = "p\nSteps: 20, Sampler: Euler a, Size: 832x1152, Face detailer: denoise=0.4/steps=16, Engine: Plinth Native"
    parsed = parse_a1111_parameters(text)
    assert parsed["enable_face_detailer"] is True
    assert parsed["face_denoise"] == 0.4
    assert parsed["face_steps"] == 16
    assert parsed["face_padding"] is None


def test_checkpoint_autov2_is_cached_and_invalidated_on_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"v1" * 1000)
    h1 = checkpoint_autov2(ckpt)
    assert h1 == hashlib.sha256(ckpt.read_bytes()).hexdigest()[:10]
    assert (tmp_path / "model.safetensors.plinth-autov2.json").exists()

    # Second call must not re-read the model file.
    def _boom(*a: Any, **kw: Any) -> Any:
        raise AssertionError("checkpoint re-hashed despite cache")

    native_prompt._AUTOV2_MEM.clear()
    monkeypatch.setattr(native_prompt.hashlib, "sha256", _boom)
    assert checkpoint_autov2(ckpt) == h1
    monkeypatch.undo()

    # Changed file (new size) -> new hash.
    ckpt.write_bytes(b"v2" * 2000)
    assert checkpoint_autov2(ckpt) == hashlib.sha256(ckpt.read_bytes()).hexdigest()[:10]


def test_checkpoint_autov2_uses_sidecar_and_never_blocks_large_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "big.safetensors"
    ckpt.write_bytes(b"z" * 4096)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    (tmp_path / "big.safetensors.plinth.json").write_text('{"sha256": "%s"}' % sha)
    assert checkpoint_autov2(ckpt) == sha[:10]

    # Large file without any cached hash: returns "" immediately and hashes in the background.
    big = tmp_path / "huge.safetensors"
    big.write_bytes(b"q" * 8192)
    monkeypatch.setattr(native_prompt, "AUTOV2_INLINE_MAX_BYTES", 16)
    started: list[Any] = []

    class _FakeThread:
        def __init__(self, target: Any, args: Any, name: str = "", daemon: bool = False) -> None:
            started.append(args)

        def start(self) -> None:
            pass

    monkeypatch.setattr(native_prompt.threading, "Thread", _FakeThread)
    assert checkpoint_autov2(big) == ""
    assert len(started) == 1
    assert checkpoint_autov2(big) == ""
    assert len(started) == 1, "duplicate background hash jobs must not be spawned"
    # Once the background job finishes, later generations include the hash.
    native_prompt._autov2_background(*started[0])
    assert checkpoint_autov2(big) == hashlib.sha256(big.read_bytes()).hexdigest()[:10]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_png_info_import_restores_face_detailer_in_frontend() -> None:
    js = (ROOT / "app" / "static" / "app.js").read_text()
    start = js.index("async function sendPngInfoToGenerate()")
    body = js[start : js.index("\nfunction wirePlinthEvents()", start)]
    assert "p.enable_face_detailer" in body
    for field in ("genEnableFaceDetailer", "genFaceDenoise", "genFaceSteps", "genFacePadding", "genFaceMaxFaces"):
        assert field in body, field
    assert 'fdCheck.dispatchEvent(new Event("change"))' in body


# ---------------------------------------------------------------------------
# 2. Caption identity stripping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "black dress",
        "a black leather jacket",
        "black background",
        "black boots",
        "wearing black",
        "black and white photo of a cat",
        "white shirt",
        "indian food on the table",
        "asian architecture",
        "a black, leather jacket",
    ],
)
def test_person_strip_preserves_color_and_scene_descriptors(text: str) -> None:
    cleaned, stripped = strip_sentence_for_goal(text, "person")
    assert cleaned == text
    assert stripped == []


def test_person_strip_removes_identity_phrases_cleanly() -> None:
    cleaned, stripped = strip_sentence_for_goal("a black woman wearing a white shirt", "person")
    assert cleaned == "a woman wearing a white shirt"
    assert stripped

    cleaned, _ = strip_sentence_for_goal("an African American man standing", "person")
    assert cleaned == "a man standing"

    cleaned, _ = strip_sentence_for_goal("an asian woman, red dress", "person")
    assert cleaned == "a woman, red dress"

    cleaned, _ = strip_sentence_for_goal("a latina woman smiling", "person")
    assert cleaned == "a woman smiling"


def test_person_strip_comma_separated_hair_leaves_no_dangling_fragment() -> None:
    cleaned, stripped = strip_sentence_for_goal(
        "A woman with long, black hair, is wearing a black dress", "person"
    )
    assert "long," not in cleaned
    assert "black hair" not in cleaned
    assert "black dress" in cleaned
    assert cleaned == "A woman, is wearing a black dress"

    cleaned, _ = strip_sentence_for_goal("a woman with long, wavy, black hair standing", "person")
    assert cleaned == "a woman standing"


def test_person_tag_strip_keeps_clothing_tags() -> None:
    kept, stripped = strip_tags_for_goal(
        ["black dress", "black leather jacket", "black background", "black boots", "black hair", "brown hair"],
        "person",
    )
    for tag in ("black dress", "black leather jacket", "black background", "black boots"):
        assert tag in kept
    assert "black hair" in stripped
    assert "brown hair" in stripped


# ---------------------------------------------------------------------------
# 3. Upscale fine-detail tile crop coordinates
# ---------------------------------------------------------------------------


def test_detail_tiles_each_receive_their_own_crop_coords(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt = tmp_path / "detail.safetensors"
    ckpt.write_bytes(b"d")
    calls: list[dict[str, Any]] = []

    class _DetailPipe:
        scheduler = None
        vae = None

        def __call__(self, **kw: Any) -> Any:
            img = kw["image"]
            imgs = img if isinstance(img, list) else [img]
            calls.append(
                {
                    "batch": len(imgs),
                    "crops": kw.get("crops_coords_top_left"),
                    "sizes": [im.size for im in imgs],
                }
            )
            return types.SimpleNamespace(images=[im.copy() for im in imgs])

    worker = _worker(monkeypatch, ckpt, _DetailPipe())
    monkeypatch.setattr(worker, "_restore_pipeline_after_upscaler", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "_offload_pipeline_for_upscaler", lambda *a, **kw: False)
    monkeypatch.setattr(
        "app.services.native_worker._upscale_image",
        lambda img, upscaler, tw, th, dirs, **kw: img.resize((tw, th), Image.Resampling.LANCZOS),
    )
    # Force the multi-tile batched path (48GB -> batch 3).
    monkeypatch.setattr("app.services.native_worker.recommended_detail_tile_batch", lambda free, total: 3)

    src = tmp_path / "src.png"
    img = Image.new("RGB", (700, 900))
    px = img.load()
    for y in range(900):
        for x in range(700):
            px[x, y] = ((x * 7) % 256, (y * 5) % 256, ((x + y) * 3) % 256)
    img.save(src)
    out = tmp_path / "out.png"

    worker.handle_upscale(
        {
            "image_path": str(src),
            "output_path": str(out),
            "upscaler_model": "Lanczos",
            "scale": 2.0,
            "detail_strength": 0.2,
            "detail_checkpoint_path": str(ckpt),
        }
    )
    assert out.exists()
    assert len(calls) > 1, "expected multiple fine-detail tiles"
    assert all(c["batch"] == 1 for c in calls), "fine-detail tiles must run per tile for exact crop conditioning"
    crops = [c["crops"] for c in calls]
    assert all(isinstance(c, tuple) and len(c) == 2 for c in crops), crops
    assert len(set(crops)) == len(crops), f"tiles shared crop coords: {crops}"
    assert (0, 0) in crops
    assert any(c[0] > 0 for c in crops) and any(c[1] > 0 for c in crops)
