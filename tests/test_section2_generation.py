"""Regression tests for Section 2 (Generation — Match & Exceed ForgeUI).

1. Native A1111/Forge 75-token chunked prompt encoder (emphasis, escaped parens, BREAK,
   mean-preserving scaling, real clip_skip 1..4 on SDXL & SD1.5, SDXL pooled weighting,
   Textual-Inversion embeddings, and split <lora:name:unet_w:te_w> weights).
2. ADetailer-level Face Detailer (YuNet primary + Haar fallback, aspect-preserving crops,
   soft-feathered masked blend preserving exterior pixels bit-for-bit, deterministic sampler,
   soft face CFG, full-image SDXL micro-conditioning).
3. Real scheduler sigma schedules (Automatic, Normal, Karras, Exponential, SGM Uniform,
   Polyexponential, Beta, AYS, Simple) + fallback warning logs + preserved UI defaults.
"""

from __future__ import annotations

import math
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from app.services import native_worker
from app.services.native_engine import NATIVE_SCHEDULERS
from app.services.native_prompt import (
    blend_face_crop_feathered,
    build_face_inpaint_mask,
    build_token_chunks,
    compute_aspect_preserving_crop_size,
    extract_loras_and_clean_prompt,
    format_prompt_with_loras,
    parse_weighted_prompt,
)
from app.services.native_worker import (
    AYS_SDXL_SIGMAS,
    NativeWorker,
    _build_scheduler,
    _detect_faces_detailed,
    _deterministic_face_sampler,
    compute_schedule_sigmas,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Pure-Python minimal Tensor + torch mock (zero external deps, runs in ms)
# ---------------------------------------------------------------------------


class _MiniTensor:
    """Lightweight 1D/2D/3D numeric tensor supporting the exact ops used by NativeWorker."""

    def __init__(self, data: Any, dtype: str = "fp32", device: str = "cpu") -> None:
        self._data = data
        self.dtype = dtype
        self.device = device

    @property
    def shape(self) -> tuple[int, ...]:
        s: list[int] = []
        cur = self._data
        while isinstance(cur, list):
            s.append(len(cur))
            cur = cur[0] if cur else None
        return tuple(s)

    def tolist(self) -> Any:
        return self._data

    def _flatten(self, cur: Any = None) -> list[float]:
        if cur is None:
            cur = self._data
        if isinstance(cur, list):
            out: list[float] = []
            for item in cur:
                out.extend(self._flatten(item))
            return out
        return [float(cur)]

    def mean(self) -> "_MiniTensor":
        vals = self._flatten()
        m = sum(vals) / max(1, len(vals))
        return _MiniTensor(m, dtype=self.dtype, device=self.device)

    def __float__(self) -> float:
        if isinstance(self._data, (int, float)):
            return float(self._data)
        vals = self._flatten()
        return float(vals[0])

    def float(self) -> "_MiniTensor":
        return _MiniTensor(self._data, dtype="fp32", device=self.device)

    def to(self, dtype: Any = None, device: Any = None) -> "_MiniTensor":
        return _MiniTensor(
            self._data,
            dtype=dtype or self.dtype,
            device=device or self.device,
        )

    def detach(self) -> "_MiniTensor":
        return self

    def cpu(self) -> "_MiniTensor":
        return self

    def view(self, *dims: int) -> "_MiniTensor":
        vals = self._flatten()
        # Handle (1, -1, 1) specifically
        if dims == (1, -1, 1):
            return _MiniTensor([[[v] for v in vals]], dtype=self.dtype, device=self.device)
        raise NotImplementedError(f"view{dims}")

    def _map_scalar(self, fn: Any, cur: Any = None) -> Any:
        if cur is None:
            cur = self._data
        if isinstance(cur, list):
            return [self._map_scalar(fn, x) for x in cur]
        return fn(float(cur))

    def __mul__(self, other: Any) -> "_MiniTensor":
        if isinstance(other, (int, float)):
            return _MiniTensor(self._map_scalar(lambda x: x * float(other)), dtype=self.dtype, device=self.device)
        if isinstance(other, _MiniTensor):
            if isinstance(other._data, (int, float)):
                return self * float(other._data)
            # Broadcast (1, T, D) * (1, T, 1)
            if len(self.shape) == 3 and other.shape == (1, self.shape[1], 1):
                out = [
                    [
                        [float(self._data[0][t][d]) * float(other._data[0][t][0]) for d in range(self.shape[2])]
                        for t in range(self.shape[1])
                    ]
                ]
                return _MiniTensor(out, dtype=self.dtype, device=self.device)
        raise NotImplementedError(f"mul {self.shape} * {getattr(other, 'shape', type(other))}")

    def __truediv__(self, other: Any) -> "_MiniTensor":
        denom = float(other)
        return _MiniTensor(self._map_scalar(lambda x: x / denom), dtype=self.dtype, device=self.device)

    def __add__(self, other: "_MiniTensor") -> "_MiniTensor":
        def _add(a: Any, b: Any) -> Any:
            if isinstance(a, list):
                return [_add(x, y) for x, y in zip(a, b)]
            return float(a) + float(b)

        return _MiniTensor(_add(self._data, other._data), dtype=self.dtype, device=self.device)


def _mini_cat(tensors: list[_MiniTensor], dim: int = 0) -> _MiniTensor:
    if dim == 1:
        # Concatenate (1, T_i, D) along T
        merged_t: list[Any] = []
        for t in tensors:
            merged_t.extend(t._data[0])
        return _MiniTensor([merged_t], dtype=tensors[0].dtype, device=tensors[0].device)
    if dim in (-1, 2):
        # Concatenate (1, T, D_i) along D
        T = len(tensors[0]._data[0])
        merged_t = []
        for ti in range(T):
            row: list[float] = []
            for t in tensors:
                row.extend(t._data[0][ti])
            merged_t.append(row)
        return _MiniTensor([merged_t], dtype=tensors[0].dtype, device=tensors[0].device)
    raise NotImplementedError(f"cat dim={dim}")


class _NoGrad:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


class _FakeGen:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.seed = 0

    def manual_seed(self, seed: int) -> "_FakeGen":
        self.seed = int(seed)
        return self


def _fake_torch_module() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.float16 = "fp16"
    mod.float32 = "fp32"
    mod.bfloat16 = "bf16"
    mod.long = "long"
    mod.tensor = lambda data, dtype="fp32", device="cpu": _MiniTensor(data, dtype=dtype, device=device)  # type: ignore
    mod.cat = _mini_cat  # type: ignore
    mod.inference_mode = lambda: _NoGrad()  # type: ignore
    mod.Generator = _FakeGen  # type: ignore
    mod.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        synchronize=lambda: None,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
    )
    return mod


class _FakeTokenizer:
    def __init__(self, pad_token_id: int = 49407) -> None:
        self.model_max_length = 77
        self.bos_token_id = 49406
        self.eos_token_id = 49407
        self.pad_token_id = pad_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        words = [w for w in text.strip().split() if w]
        return [100 + (sum(ord(c) for c in w) % 900) for w in words]


class _FakeCLIPTextEncoder:
    def __init__(self, hidden_size: int, num_layers: int = 12) -> None:
        self.config = types.SimpleNamespace(hidden_size=hidden_size)
        self.device = "cpu"
        self.num_layers = num_layers
        self.final_ln_calls = 0
        self.text_model = types.SimpleNamespace(final_layer_norm=self._final_ln)

    def _final_ln(self, z: _MiniTensor) -> _MiniTensor:
        self.final_ln_calls += 1
        return z * 1.05

    def __call__(self, input_ids: _MiniTensor, output_hidden_states: bool = False) -> Any:
        ids = input_ids._data[0]
        d = self.config.hidden_size
        # Produce (num_layers + 1) distinct hidden state layers
        hidden_states = []
        for layer_idx in range(self.num_layers + 1):
            layer_scale = 1.0 + 0.1 * (layer_idx + 1)
            seq = [
                [round(((tok % 97) / 50.0 + 0.5) * layer_scale + 0.01 * di, 6) for di in range(d)]
                for tok in ids
            ]
            hidden_states.append(_MiniTensor([seq], dtype="fp32"))
        # Pooled vector depends on content tokens
        content_sum = sum(t for t in ids if t not in (0, 49406, 49407))
        pooled = _MiniTensor([[(content_sum % 100) / 100.0 + 0.1 * (di + 1) for di in range(d)]], dtype="fp32")
        return types.SimpleNamespace(
            hidden_states=tuple(hidden_states),
            last_hidden_state=hidden_states[-1],
            text_embeds=pooled,
        )


# ---------------------------------------------------------------------------
# Part 1: Native A1111/Forge Prompt Encoder + TI Embeddings + Split LoRAs
# ---------------------------------------------------------------------------


def test_prompt_emphasis_and_escaped_parens() -> None:
    chunks = parse_weighted_prompt(r"(cat:1.3), (dog: 1.4), ((fox)), [wolf], \(literal\), \[tag\]")
    assert len(chunks) == 1
    spans = {txt.strip(" ,"): w for txt, w in chunks[0] if txt.strip(" ,")}
    assert math.isclose(spans["cat"], 1.3, rel_tol=1e-5)
    assert math.isclose(spans["dog"], 1.4, rel_tol=1e-5)
    assert math.isclose(spans["fox"], 1.21, rel_tol=1e-5)
    assert math.isclose(spans["wolf"], 1.0 / 1.1, rel_tol=1e-5)
    # Escaped literal parens/brackets stay literal with weight 1.0
    combined_text = "".join(t for t, _ in chunks[0])
    assert "(literal)" in combined_text
    assert "[tag]" in combined_text
    for txt, w in chunks[0]:
        if "(literal)" in txt or "[tag]" in txt:
            assert math.isclose(w, 1.0, rel_tol=1e-5)


def test_break_real_75_token_chunk_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_module())
    worker = NativeWorker(cancel_flag_path="")
    worker.arch = "sdxl"
    worker.pipe = types.SimpleNamespace(
        tokenizer=_FakeTokenizer(pad_token_id=49407),
        text_encoder=_FakeCLIPTextEncoder(hidden_size=4, num_layers=12),
        tokenizer_2=_FakeTokenizer(pad_token_id=0),
        text_encoder_2=_FakeCLIPTextEncoder(hidden_size=6, num_layers=16),
    )

    out_break = worker._encode_prompts("a cat BREAK b dog", "low quality", clip_skip=1)
    out_comma = worker._encode_prompts("a cat, b dog", "low quality", clip_skip=1)

    # BREAK creates 2 full 77-token chunks -> sequence length 154, hidden dim 4 + 6 = 10
    assert out_break["prompt_embeds"].shape == (1, 154, 10)
    assert out_break["negative_prompt_embeds"].shape == (1, 154, 10)
    # Comma stays in 1 chunk -> sequence length 77
    assert out_comma["prompt_embeds"].shape == (1, 77, 10)
    assert out_comma["negative_prompt_embeds"].shape == (1, 77, 10)


def test_mean_preserving_token_scaling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_module())
    worker = NativeWorker(cancel_flag_path="")
    worker.arch = "sdxl"
    worker.pipe = types.SimpleNamespace(
        tokenizer=_FakeTokenizer(),
        text_encoder=_FakeCLIPTextEncoder(hidden_size=4, num_layers=12),
        tokenizer_2=_FakeTokenizer(pad_token_id=0),
        text_encoder_2=_FakeCLIPTextEncoder(hidden_size=6, num_layers=16),
    )

    base = worker._encode_prompts("a cat sits", "", clip_skip=1)
    weighted = worker._encode_prompts("a (cat:1.6) sits", "", clip_skip=1)

    # Token index 2 ("cat", after BOS=0, "a"=1) must have higher magnitude when weighted
    base_cat = base["prompt_embeds"].tolist()[0][2]
    weighted_cat = weighted["prompt_embeds"].tolist()[0][2]
    assert sum(weighted_cat) > sum(base_cat)

    # Overall mean of each encoder chunk is preserved by A1111/Forge mean-preserving scaling
    assert math.isclose(
        float(base["prompt_embeds"].mean()),
        float(weighted["prompt_embeds"].mean()),
        rel_tol=1e-4,
    )


def test_clip_skip_produces_distinct_layers_sdxl_and_sd15(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_module())
    worker = NativeWorker(cancel_flag_path="")
    worker.arch = "sdxl"
    worker.pipe = types.SimpleNamespace(
        tokenizer=_FakeTokenizer(),
        text_encoder=_FakeCLIPTextEncoder(hidden_size=4, num_layers=12),
        tokenizer_2=_FakeTokenizer(pad_token_id=0),
        text_encoder_2=_FakeCLIPTextEncoder(hidden_size=6, num_layers=16),
    )

    sdxl_means = [
        round(float(worker._encode_prompts("portrait of a knight", "", clip_skip=cs)["prompt_embeds"].mean()), 6)
        for cs in (1, 2, 3, 4)
    ]
    assert len(set(sdxl_means)) == 4, f"Expected 4 distinct SDXL clip_skip outputs, got {sdxl_means}"

    # SD 1.5 also selects 4 distinct layers and applies final_layer_norm
    te15 = _FakeCLIPTextEncoder(hidden_size=4, num_layers=12)
    worker.arch = "sd15"
    worker.pipe = types.SimpleNamespace(tokenizer=_FakeTokenizer(), text_encoder=te15)
    sd15_means = [
        round(float(worker._encode_prompts("portrait of a knight", "", clip_skip=cs)["prompt_embeds"].mean()), 6)
        for cs in (1, 2, 3, 4)
    ]
    assert len(set(sd15_means)) == 4, f"Expected 4 distinct SD1.5 clip_skip outputs, got {sd15_means}"
    assert te15.final_ln_calls >= 8  # pos + neg for each of 4 calls


def test_sdxl_pooled_embeddings_weighted_across_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_module())
    worker = NativeWorker(cancel_flag_path="")
    worker.arch = "sdxl"
    worker.pipe = types.SimpleNamespace(
        tokenizer=_FakeTokenizer(),
        text_encoder=_FakeCLIPTextEncoder(hidden_size=4, num_layers=12),
        tokenizer_2=_FakeTokenizer(pad_token_id=0),
        text_encoder_2=_FakeCLIPTextEncoder(hidden_size=6, num_layers=16),
    )

    out_equal = worker._encode_prompts("cat BREAK dog", "", clip_skip=1)
    out_weighted = worker._encode_prompts("(cat:1.8) BREAK dog", "", clip_skip=1)
    assert out_equal["pooled_prompt_embeds"].shape == (1, 6)
    assert out_weighted["pooled_prompt_embeds"].shape == (1, 6)
    # Weighting chunk 1 shifts the weighted pooled average toward chunk 1 cleanly
    assert out_equal["pooled_prompt_embeds"].tolist() != out_weighted["pooled_prompt_embeds"].tolist()


def test_textual_inversion_embeddings_loaded_and_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_module())
    emb_dir = tmp_path / "embeddings"
    emb_dir.mkdir()
    ti_file = emb_dir / "EasyNegative.safetensors"
    ti_file.write_bytes(b"fake-ti-weights")

    fake_st = types.ModuleType("safetensors.torch")
    fake_st.load_file = lambda path, device="cpu": {  # type: ignore
        "clip_l": _MiniTensor([[0.1] * 4]),
        "clip_g": _MiniTensor([[0.2] * 6]),
    }
    monkeypatch.setitem(sys.modules, "safetensors", types.ModuleType("safetensors"))
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st)

    ti_calls: list[dict[str, Any]] = []

    class _PipeWithTI:
        tokenizer = _FakeTokenizer()
        text_encoder = _FakeCLIPTextEncoder(hidden_size=4, num_layers=12)
        tokenizer_2 = _FakeTokenizer(pad_token_id=0)
        text_encoder_2 = _FakeCLIPTextEncoder(hidden_size=6, num_layers=16)

        def load_textual_inversion(self, emb: Any, *, token: str, text_encoder: Any, tokenizer: Any) -> None:
            ti_calls.append({"token": token, "dim": emb.shape[-1]})

    worker = NativeWorker(cancel_flag_path="")
    worker.arch = "sdxl"
    worker.pipe = _PipeWithTI()

    # Non-matching prompt -> safe no-op
    worker._encode_prompts("sunny beach", "blurry", clip_skip=1, embeddings_dirs=[str(emb_dir)])
    assert ti_calls == []

    # Matching trigger (case-insensitive) -> loads both clip_l (4) and clip_g (6) once
    worker._encode_prompts("portrait", "easynegative, blurry", clip_skip=1, embeddings_dirs=[str(emb_dir)])
    assert ti_calls == [
        {"token": "EasyNegative", "dim": 4},
        {"token": "EasyNegative", "dim": 6},
    ]

    # Second call with same unchanged file -> cached, not reloaded
    worker._encode_prompts("portrait 2", "EasyNegative", clip_skip=1, embeddings_dirs=[str(emb_dir)])
    assert len(ti_calls) == 2


def test_split_lora_weights_unet_vs_te_and_default_te(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_module())
    lora_file = tmp_path / "my_style.safetensors"
    lora_file.write_bytes(b"fake-lora")

    clean, parsed = extract_loras_and_clean_prompt("hero <lora:my_style:0.8:0.4>")
    assert clean == "hero"
    assert parsed == [{"name": "my_style", "weight": 0.8, "te_weight": 0.4}]
    assert format_prompt_with_loras(clean, parsed) == "hero <lora:my_style:0.8:0.4>"

    events: list[tuple[str, Any]] = []

    class _FakeLoRAPipe:
        text_encoder = object()
        text_encoder_2 = object()

        def load_lora_weights(self, folder: str, weight_name: str, adapter_name: str) -> None:
            events.append(("load", adapter_name))

        def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
            events.append(("set_adapters", list(adapter_weights)))

        def fuse_lora(self, components: Any = None) -> None:
            events.append(("fuse", list(components) if components is not None else "all"))

        def unfuse_lora(self) -> None:
            events.append(("unfuse", None))

        def delete_adapters(self, names: list[str]) -> None:
            events.append(("delete", list(names)))

        def unload_lora_weights(self) -> None:
            events.append(("unload", None))

    worker = NativeWorker(cancel_flag_path="")
    worker.pipe = _FakeLoRAPipe()

    # 1) Split UNet=0.8, TE=0.4
    worker._sync_loras([{"name": "my_style", "path": str(lora_file), "weight": 0.8, "te_weight": 0.4}])
    assert ("set_adapters", [0.8]) in events
    assert ("fuse", ["unet"]) in events
    assert ("set_adapters", [0.4]) in events
    assert ("fuse", ["text_encoder", "text_encoder_2"]) in events
    assert worker.loras_fused is True

    # 2) Default te_weight = unet_weight when omitted -> unfuses first, then single unified fuse
    events.clear()
    worker._sync_loras([{"name": "my_style", "path": str(lora_file), "weight": 0.7}])
    assert ("unfuse", None) in events
    assert ("set_adapters", [0.7]) in events
    assert ("fuse", "all") in events

    # 3) Clearing LoRAs unfuses and unloads cleanly
    events.clear()
    worker._sync_loras([])
    assert ("unfuse", None) in events
    assert ("unload", None) in events
    assert worker.loaded_loras == {}


# ---------------------------------------------------------------------------
# Part 2: ADetailer-Level Face Detailer
# ---------------------------------------------------------------------------


def test_face_detector_yunet_primary_and_haar_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_np = types.ModuleType("numpy")
    fake_np.array = lambda img: [[0]]  # type: ignore

    yunet_file = tmp_path / "face_detection_yunet_2023mar.onnx"
    yunet_file.write_bytes(b"0" * 20_000)

    class _FakeYuNet:
        def detect(self, bgr: Any) -> tuple[int, list[list[float]]]:
            return 1, [[100.0, 120.0, 80.0, 90.0, 0.95]]

    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.COLOR_RGB2BGR = 1  # type: ignore
    fake_cv2.COLOR_RGB2GRAY = 2  # type: ignore
    fake_cv2.cvtColor = lambda arr, code: arr  # type: ignore
    fake_cv2.FaceDetectorYN = types.SimpleNamespace(create=lambda *a, **kw: _FakeYuNet())  # type: ignore
    haar_dir = tmp_path / "haarcascades"
    haar_dir.mkdir()
    (haar_dir / "haarcascade_frontalface_default.xml").write_text("<xml/>")
    fake_cv2.data = types.SimpleNamespace(haarcascades=str(haar_dir))  # type: ignore

    class _FakeCascade:
        def __init__(self, path: str) -> None:
            self.path = path

        def detectMultiScale(self, *a: Any, **kw: Any) -> list[tuple[int, int, int, int]]:
            return [(50, 60, 70, 70)]

    fake_cv2.CascadeClassifier = _FakeCascade  # type: ignore

    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setenv("PLINTH_YUNET_MODEL_PATH", str(yunet_file))

    img = Image.new("RGB", (832, 1152), (120, 120, 120))
    entries, note = _detect_faces_detailed(img, padding=48, max_faces=3)
    assert len(entries) == 1
    assert "(YuNet)" in note
    assert entries[0][1] == (100, 120, 180, 210)

    # Remove YuNet path -> graceful Haar fallback
    monkeypatch.setenv("PLINTH_YUNET_MODEL_PATH", str(tmp_path / "missing.onnx"))
    entries2, note2 = _detect_faces_detailed(img, padding=48, max_faces=3)
    assert len(entries2) == 1
    assert "(Haar)" in note2


def test_aspect_preserving_face_crop_geometry() -> None:
    # Tall non-square edge crop (180x320, aspect 0.5625) must NOT be squashed to 768x768
    w1, h1 = compute_aspect_preserving_crop_size(180, 320, target_long_side=768, multiple=8)
    assert h1 == 768
    assert w1 % 8 == 0
    assert w1 != 768
    assert abs((w1 / h1) - (180 / 320)) < 0.02

    # Wide non-square edge crop (400x200, aspect 2.0)
    w2, h2 = compute_aspect_preserving_crop_size(400, 200, target_long_side=768, multiple=8)
    assert (w2, h2) == (768, 384)


def test_face_detailer_masked_blend_preserves_exterior_pixels_bit_for_bit() -> None:
    base = Image.new("RGB", (400, 400), (40, 80, 120))
    refined = Image.new("RGB", (200, 200), (240, 20, 20))
    box = (100, 100, 300, 300)
    face_rect = (140, 140, 260, 260)

    mask = build_face_inpaint_mask(200, 200, feather_ratio=0.18, inner_rect=(40, 40, 160, 160))
    # Outer 2px rim must be strictly 0 (zero rectangular halo/seam)
    for x in range(200):
        assert mask.getpixel((x, 0)) == 0
        assert mask.getpixel((x, 199)) == 0
    for y in range(200):
        assert mask.getpixel((0, y)) == 0
        assert mask.getpixel((199, y)) == 0

    blended = blend_face_crop_feathered(base, refined, box, feather_ratio=0.18, face_rect=face_rect)
    # Center of face takes refined color
    assert blended.getpixel((200, 200)) == (240, 20, 20)
    # Box corners & exterior pixels are preserved bit-for-bit
    assert blended.getpixel((100, 100)) == (40, 80, 120)
    assert blended.getpixel((299, 299)) == (40, 80, 120)
    assert blended.getpixel((10, 10)) == (40, 80, 120)
    assert blended.getpixel((390, 390)) == (40, 80, 120)


def test_face_detailer_deterministic_sampler_soft_cfg_and_sdxl_micro_conditioning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_module())
    assert _deterministic_face_sampler("Euler a") == "Euler"
    assert _deterministic_face_sampler("DPM++ 2M SDE") == "DPM++ 2M"
    assert _deterministic_face_sampler("DPM++ SDE") == "DPM++ 2M"
    assert _deterministic_face_sampler("DPM++ 2M") == "DPM++ 2M"

    # Simulate an edge-clamped non-square face crop (0, 100, 180, 420) on an 832x1152 portrait
    monkeypatch.setattr(
        native_worker,
        "_detect_faces_detailed",
        lambda img, padding=48, max_faces=3: (
            [((0, 100, 180, 420), (10, 150, 130, 370))],
            "Face Detailer refined 1 face(s) (YuNet).",
        ),
    )

    built_schedulers: list[tuple[str, str]] = []
    orig_sched = object()
    det_sched = object()

    def _fake_build_sched(pipe: Any, sampler: str, sched: str) -> Any:
        built_schedulers.append((sampler, sched))
        return det_sched

    monkeypatch.setattr(native_worker, "_build_scheduler", _fake_build_sched)

    recorded_kwargs: list[dict[str, Any]] = []

    class _FakeImg2ImgPipe:
        scheduler = orig_sched

        def __call__(self, **kw: Any) -> Any:
            recorded_kwargs.append(kw)
            assert self.scheduler is det_sched  # deterministic scheduler active during call
            return types.SimpleNamespace(images=[Image.new("RGB", kw["image"].size, (200, 180, 160))])

    worker = NativeWorker(cancel_flag_path="")
    worker.arch = "sdxl"
    worker.img2img_pipe = _FakeImg2ImgPipe()

    src = Image.new("RGB", (832, 1152), (30, 40, 50))
    out, note = worker._run_face_detailer(
        src,
        cond_kwargs={"prompt": "portrait"},
        seed=42,
        cfg_scale=7.5,
        face_denoise=0.35,
        face_steps=16,
        face_padding=48,
        face_max_faces=3,
        sampler_name="Euler a",
        scheduler_name="Karras",
    )
    assert "(YuNet)" in note
    assert built_schedulers == [("Euler", "Karras")]
    # Original scheduler restored after face pass
    assert worker.img2img_pipe.scheduler is orig_sched
    assert len(recorded_kwargs) == 1
    kw = recorded_kwargs[0]
    assert kw["guidance_scale"] == 5.0  # softened from 7.5
    assert kw["original_size"] == (1152, 832)  # full-image (H, W)
    assert kw["crops_coords_top_left"] == (100, 0)  # exact (y1, x1)
    assert kw["image"].size == (432, 768)  # aspect-preserving, NOT 768x768
    assert kw["target_size"] == (768, 432)
    # Exterior pixel outside face crop untouched
    assert out.getpixel((700, 900)) == (30, 40, 50)


# ---------------------------------------------------------------------------
# Part 3: Real Scheduler Schedules (SGM Uniform, Polyexponential, Normal, Beta, AYS)
# ---------------------------------------------------------------------------


def test_all_scheduler_schedules_distinct_and_monotonic() -> None:
    schedules = [
        "Automatic",
        "Normal",
        "Karras",
        "Exponential",
        "SGM Uniform",
        "Polyexponential",
        "Beta",
        "AYS",
        "Simple",
    ]
    results: dict[str, list[float]] = {}
    for name in schedules:
        sigmas = compute_schedule_sigmas(name, num_steps=20)
        assert len(sigmas) == 21, f"{name} expected 21 sigmas"
        assert sigmas[-1] == 0.0, f"{name} must terminate at 0.0"
        for a, b in zip(sigmas, sigmas[1:]):
            assert a >= b, f"{name} not monotonic descending: {a} < {b}"
        results[name] = sigmas

    # Verify the 8 primary schedules are all pairwise distinct
    primary = [
        "Automatic",
        "Normal",
        "Karras",
        "Exponential",
        "SGM Uniform",
        "Polyexponential",
        "Beta",
        "AYS",
    ]
    for i, a in enumerate(primary):
        for b in primary[i + 1 :]:
            max_diff = max(abs(x - y) for x, y in zip(results[a], results[b]))
            assert max_diff > 1e-3, f"Schedules {a} and {b} produced identical sigmas (max_diff={max_diff})"

    # AYS at 11 steps matches NVIDIA's published SDXL 10-step sigma points directly
    ays_11 = compute_schedule_sigmas("AYS", num_steps=11)
    for got, exp in zip(ays_11[:-1], AYS_SDXL_SIGMAS):
        assert math.isclose(got, exp, rel_tol=1e-4)


def test_build_scheduler_attaches_custom_schedules_and_warns_on_fallback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "torch", _fake_torch_module())