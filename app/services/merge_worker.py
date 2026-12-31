"""Clean-room streaming tensor merge & LoRA worker for Plinth (Phase 1).

Runs as an isolated subprocess (Kohya Python on RunPod, or any Python with numpy/torch).
Streams one tensor at a time via header-first safetensors I/O so peak host RAM stays low,
writes to a hidden .part file, verifies exact byte length, and atomically renames into place.

Emits structured JSON lines to stdout:
  {"event": "progress", "percent": 0..100, "message": "..."}
  {"event": "log", "message": "..."}
  {"event": "done", "result": {...}}
  {"event": "error", "error": "..."}
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import struct
import sys
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Optional

import numpy as np


# Ensure repo root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.services.merge_catalog import (  # noqa: E402
    MERGE_METHODS_BY_ID,
    classify_sdxl_key,
    resolve_block_weights,
)
from app.services.safetensors_io import (  # noqa: E402
    DTYPE_BYTES,
    detect_architecture_from_header,
    detect_module_role_from_header,
    remap_override_keys,
)
from app.services.lora_key_compat import canonical_lora_path_for_load  # noqa: E402

# ---------------------------------------------------------------------------
# Cancellation & JSON-Line Event Protocol
# ---------------------------------------------------------------------------

_CANCELLED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global _CANCELLED
    _CANCELLED = True


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT, _handle_signal)


def emit(event: str, **kwargs: Any) -> None:
    payload = {"event": event, **kwargs}
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


class CancelledError(RuntimeError):
    pass


def check_cancelled() -> None:
    if _CANCELLED:
        raise CancelledError("Job cancelled by user.")


# ---------------------------------------------------------------------------
# Zero-RAM-bloat Safetensors Reader & Header-First Streaming Writer
# ---------------------------------------------------------------------------

PRECISION_TO_ST_DTYPE = {
    "fp32": "F32",
    "fp16": "F16",
    "bf16": "BF16",
    "F32": "F32",
    "F16": "F16",
    "BF16": "BF16",
}

FLOAT_ST_DTYPES = {"F16", "BF16", "F32", "F64"}


def bf16_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even for bfloat16
    rounding_bias = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16 = ((u32 + rounding_bias) >> 16).astype("<u2")
    return bf16.tobytes()


def raw_to_f32(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "BF16":
        return bf16_bytes_to_f32(raw, shape)
    if dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float32)
    raise ValueError(f"Unsupported float dtype for math: {dtype}")


def f32_to_raw(arr: np.ndarray, target_dtype: str) -> bytes:
    if target_dtype == "F32":
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if target_dtype == "F16":
        clipped = np.clip(arr, -65504.0, 65504.0)
        return np.ascontiguousarray(clipped, dtype="<f2").tobytes()
    if target_dtype == "BF16":
        return f32_to_bf16_bytes(arr)
    raise ValueError(f"Unsupported output float dtype: {target_dtype}")


class SafeTensorReader:
    """Lazy, streaming safetensors reader that reads only one tensor's byte range at a time."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fp: BinaryIO = open(self.path, "rb")
        raw_len = self._fp.read(8)
        if len(raw_len) != 8:
            self._fp.close()
            raise ValueError(f"Not a safetensors file: {path}")
        self.header_len = struct.unpack("<Q", raw_len)[0]
        header_bytes = self._fp.read(self.header_len)
        self.header: dict[str, Any] = json.loads(header_bytes)
        self.data_offset = 8 + self.header_len
        self.metadata: dict[str, Any] = (
            dict(self.header.get("__metadata__") or {})
            if isinstance(self.header.get("__metadata__"), dict)
            else {}
        )
        self.tensors: dict[str, dict[str, Any]] = {
            k: v for k, v in self.header.items() if k != "__metadata__" and isinstance(v, dict)
        }

    def keys(self) -> list[str]:
        return list(self.tensors.keys())

    def __contains__(self, key: str) -> bool:
        return key in self.tensors

    def info(self, key: str) -> dict[str, Any]:
        return self.tensors[key]

    def read_raw(self, key: str) -> bytes:
        meta = self.tensors[key]
        start, end = meta["data_offsets"]
        self._fp.seek(self.data_offset + start)
        data = self._fp.read(end - start)
        if len(data) != end - start:
            raise IOError(f"Truncated tensor {key} in {self.path}")
        return data

    def read_f32(self, key: str) -> np.ndarray:
        meta = self.tensors[key]
        return raw_to_f32(self.read_raw(key), meta["dtype"], meta["shape"])

    def close(self) -> None:
        try:
            self._fp.close()
        except Exception:
            pass

    def __enter__(self) -> "SafeTensorReader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class StreamSafetensorsWriter:
    """Header-first streaming safetensors writer with atomic .part -> final rename."""

    def __init__(
        self,
        output_path: Path,
        plan: list[tuple[str, list[int], str]],
        metadata: Optional[dict[str, str]] = None,
        job_id: str = "",
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = job_id or uuid.uuid4().hex[:8]
        self.part_path = self.output_path.parent / f".{self.output_path.name}.{suffix}.part"
        self.plan = plan
        self.expected_sizes: dict[str, int] = {}

        header_obj: dict[str, Any] = {}
        if metadata:
            header_obj["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

        offset = 0
        for key, shape, dtype in plan:
            elems = 1
            for d in shape:
                elems *= int(d)
            nbytes = elems * DTYPE_BYTES[dtype]
            header_obj[key] = {
                "dtype": dtype,
                "shape": [int(d) for d in shape],
                "data_offsets": [offset, offset + nbytes],
            }
            self.expected_sizes[key] = nbytes
            offset += nbytes

        self._header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
        self._expected_total_bytes = 8 + len(self._header_bytes) + offset
        self._fp: Optional[BinaryIO] = None
        self._written_keys = 0

    def __enter__(self) -> "StreamSafetensorsWriter":
        self._fp = open(self.part_path, "wb")
        self._fp.write(struct.pack("<Q", len(self._header_bytes)))
        self._fp.write(self._header_bytes)
        return self

    def write_raw(self, key: str, raw: bytes) -> None:
        if self._fp is None:
            raise RuntimeError("Writer not opened")
        expected = self.expected_sizes[key]
        if len(raw) != expected:
            raise ValueError(f"Tensor {key} byte length mismatch: expected {expected}, got {len(raw)}")
        self._fp.write(raw)
        self._written_keys += 1

    def finish(self) -> int:
        if self._fp is None:
            raise RuntimeError("Writer not opened")
        if self._written_keys != len(self.plan):
            raise RuntimeError(f"Incomplete write: wrote {self._written_keys}/{len(self.plan)} tensors")
        self._fp.flush()
        os.fsync(self._fp.fileno())
        self._fp.close()
        self._fp = None
        actual_size = self.part_path.stat().st_size
        if actual_size != self._expected_total_bytes:
            raise IOError(
                f"Output size mismatch: expected {self._expected_total_bytes}, got {actual_size}"
            )
        os.replace(self.part_path, self.output_path)
        return actual_size

    def abort(self) -> None:
        if self._fp is not None:
            try:
                self._fp.close()
            except Exception:
                pass
            self._fp = None
        if self.part_path.exists():
            try:
                self.part_path.unlink()
            except OSError:
                pass

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        if exc_type is not None or self._fp is not None:
            self.abort()


# ---------------------------------------------------------------------------
# Clean-Room Tensor Merge Math (All 11 Methods, float32)
# ---------------------------------------------------------------------------

def _deterministic_rng(key: str, base_seed: int = 42) -> np.random.Generator:
    digest = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], "little")
    return np.random.default_rng(seed_int)


def _slerp_vectors(a: np.ndarray, b: np.ndarray, alpha: float, dot_threshold: float = 0.9995) -> np.ndarray:
    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    na = float(np.linalg.norm(a_flat))
    nb = float(np.linalg.norm(b_flat))
    if na < 1e-12 or nb < 1e-12:
        return (1.0 - alpha) * a + alpha * b
    dot = float(np.dot(a_flat / na, b_flat / nb))
    dot = max(-1.0, min(1.0, dot))
    if abs(dot) > dot_threshold:
        return (1.0 - alpha) * a + alpha * b
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1e-12:
        return (1.0 - alpha) * a + alpha * b
    s0 = math.sin((1.0 - alpha) * theta) / sin_theta
    s1 = math.sin(alpha * theta) / sin_theta
    return (s0 * a + s1 * b).astype(np.float32)


def _slerp_rowwise(a: np.ndarray, b: np.ndarray, alpha: float, dot_threshold: float = 0.9995) -> np.ndarray:
    if a.ndim < 2 or a.shape[0] <= 1:
        return _slerp_vectors(a, b, alpha, dot_threshold)
    orig_shape = a.shape
    a2 = a.reshape(orig_shape[0], -1)
    b2 = b.reshape(orig_shape[0], -1)
    na = np.linalg.norm(a2, axis=1, keepdims=True)
    nb = np.linalg.norm(b2, axis=1, keepdims=True)
    valid = (na > 1e-12) & (nb > 1e-12)
    safe_na = np.where(valid, na, 1.0)
    safe_nb = np.where(valid, nb, 1.0)
    dot = np.sum((a2 / safe_na) * (b2 / safe_nb), axis=1, keepdims=True)
    dot = np.clip(dot, -1.0, 1.0)
    use_slerp = valid & (np.abs(dot) <= dot_threshold)
    theta = np.arccos(np.where(use_slerp, dot, 0.0))
    sin_theta = np.sin(theta)
    safe_sin = np.where(np.abs(sin_theta) > 1e-12, sin_theta, 1.0)
    s0 = np.sin((1.0 - alpha) * theta) / safe_sin
    s1 = np.sin(alpha * theta) / safe_sin
    slerped = s0 * a2 + s1 * b2
    lerped = (1.0 - alpha) * a2 + alpha * b2
    out = np.where(use_slerp, slerped, lerped)
    return out.reshape(orig_shape).astype(np.float32)


def _trim_top_k(delta: np.ndarray, density: float) -> np.ndarray:
    density = max(0.0, min(1.0, float(density)))
    if density >= 1.0:
        return delta
    if density <= 0.0 or delta.size == 0:
        return np.zeros_like(delta)
    abs_d = np.abs(delta).reshape(-1)
    k = max(1, int(round(density * abs_d.size)))
    if k >= abs_d.size:
        return delta
    thresh = np.partition(abs_d, abs_d.size - k)[abs_d.size - k]
    return np.where(np.abs(delta) >= thresh, delta, np.float32(0.0))


def _ties_disjoint_merge(deltas: list[np.ndarray], weights: list[float]) -> np.ndarray:
    weighted = [d * float(w) for d, w in zip(deltas, weights)]
    total = np.zeros_like(weighted[0], dtype=np.float32)
    for wd in weighted:
        total += wd
    elected_sign = np.sign(total)
    accum = np.zeros_like(total, dtype=np.float32)
    count = np.zeros_like(total, dtype=np.float32)
    for wd in weighted:
        agree = (np.sign(wd) == elected_sign) & (wd != 0)
        accum += np.where(agree, wd, np.float32(0.0))
        count += agree.astype(np.float32)
    return np.where(count > 0, accum / np.maximum(count, 1.0), np.float32(0.0))


def merge_tensor(
    method: str,
    a: np.ndarray,
    donors: list[np.ndarray],
    donor_weights: list[float],
    alpha: float,
    c: Optional[np.ndarray] = None,
    *,
    density: float = 0.5,
    epsilon: float = 0.1,
    gamma: float = 0.01,
    nuslerp_rowwise: bool = False,
    norm_clamp: bool = False,
    key: str = "",
    seed: int = 42,
) -> np.ndarray:
    """Apply one of the 11 clean-room merge methods to float32 tensors."""
    if not donors or alpha == 0.0:
        return a.astype(np.float32, copy=True)

    b = donors[0]
    w_sum = sum(donor_weights) if donor_weights else 1.0
    norm_w = [w / w_sum for w in donor_weights] if w_sum > 0 else [1.0 / len(donors)] * len(donors)

    if method == "weighted_sum":
        if len(donors) == 1:
            out = (1.0 - alpha) * a + alpha * b
        else:
            blended_donors = np.zeros_like(a, dtype=np.float32)
            for d, w in zip(donors, norm_w):
                blended_donors += float(w) * d
            out = (1.0 - alpha) * a + alpha * blended_donors

    elif method == "slerp":
        out = _slerp_vectors(a, b, alpha)

    elif method == "add_difference":
        ref = c if c is not None else a
        out = a + alpha * (b - ref)

    elif method == "train_difference":
        ref = c if c is not None else a
        diff_bc = b - ref
        diff_ac = a - ref
        norm_bc = float(np.linalg.norm(diff_bc))
        norm_ac = float(np.linalg.norm(diff_ac))
        if norm_bc < 1e-12:
            out = a.copy()
        elif norm_ac < 1e-12:
            out = a + alpha * diff_bc
        else:
            cos_sim = float(np.sum(diff_ac * diff_bc) / (norm_ac * norm_bc))
            cos_sim = max(-1.0, min(1.0, cos_sim))
            # Scale down where A already moved along B-C; full strength when orthogonal/opposite
            adaptive = max(0.0, min(1.0, 1.0 - 0.5 * max(0.0, cos_sim)))
            out = a + (alpha * adaptive) * diff_bc

    elif method == "task_arithmetic":
        ref = c if c is not None else a
        delta_sum = np.zeros_like(a, dtype=np.float32)
        for d, w in zip(donors, donor_weights):
            delta_sum += float(w) * (d - ref)
        out = a + alpha * delta_sum

    elif method == "ties":
        ref = c if c is not None else a
        trimmed = [_trim_top_k(d - ref, density) for d in donors]
        if len(trimmed) == 1:
            merged_delta = trimmed[0] * float(donor_weights[0])
        else:
            merged_delta = _ties_disjoint_merge(trimmed, donor_weights)
        out = a + alpha * merged_delta

    elif method == "dare":
        ref = c if c is not None else a
        p = max(1e-4, min(1.0, float(density)))
        rng = _deterministic_rng(key, seed)
        delta_sum = np.zeros_like(a, dtype=np.float32)
        for d, w in zip(donors, donor_weights):
            delta = d - ref
            if p < 1.0:
                mask = rng.random(delta.shape, dtype=np.float32) < p
                delta = np.where(mask, delta / np.float32(p), np.float32(0.0))
            delta_sum += float(w) * delta
        out = a + alpha * delta_sum

    elif method == "breadcrumbs":
        ref = c if c is not None else a
        g = max(0.0, min(0.49, float(gamma)))
        keep_density = max(0.0, min(1.0 - g, float(density)))
        delta_sum = np.zeros_like(a, dtype=np.float32)
        for d, w in zip(donors, donor_weights):
            delta = d - ref
            abs_d = np.abs(delta).reshape(-1)
            if abs_d.size > 0:
                high_q = 1.0 - g
                low_q = max(0.0, high_q - keep_density)
                hi_thr = np.quantile(abs_d, high_q) if g > 0 else np.inf
                lo_thr = np.quantile(abs_d, low_q) if low_q > 0 else 0.0
                mask = (np.abs(delta) >= lo_thr) & (np.abs(delta) <= hi_thr)
                delta = np.where(mask, delta, np.float32(0.0))
            delta_sum += float(w) * delta
        out = a + alpha * delta_sum

    elif method == "della":
        ref = c if c is not None else a
        p_keep = max(1e-4, min(1.0, float(density)))
        eps = max(0.0, min(0.49, float(epsilon)))
        rng = _deterministic_rng(key, seed)
        pruned: list[np.ndarray] = []
        for d in donors:
            delta = d - ref
            if p_keep >= 1.0 or delta.size <= 1:
                pruned.append(delta)
            else:
                flat_abs = np.abs(delta).reshape(-1)
                order = np.argsort(flat_abs, kind="mergesort")
                ranks = np.empty_like(order, dtype=np.float32)
                ranks[order] = np.linspace(-1.0, 1.0, flat_abs.size, dtype=np.float32)
                # Smaller magnitudes -> lower keep probability; larger -> higher keep probability
                keep_prob = np.clip(p_keep + eps * ranks, 1e-4, 1.0).reshape(delta.shape)
                mask = rng.random(delta.shape, dtype=np.float32) < keep_prob
                pruned.append(np.where(mask, delta / keep_prob, np.float32(0.0)))
        if len(pruned) == 1:
            merged_delta = pruned[0] * float(donor_weights[0])
        else:
            merged_delta = _ties_disjoint_merge(pruned, donor_weights)
        out = a + alpha * merged_delta

    elif method == "nuslerp":
        if len(donors) == 1:
            target = b
        else:
            # Barycentric normalized target across donors
            target = np.zeros_like(a, dtype=np.float32)
            for d, w in zip(donors, norm_w):
                target += float(w) * d
        if nuslerp_rowwise:
            out = _slerp_rowwise(a, target, alpha)
        else:
            out = _slerp_vectors(a, target, alpha)

    elif method == "model_stock":
        ref = c if c is not None else a
        deltas = [d - ref for d in donors]
        n = len(deltas)
        centroid = np.zeros_like(a, dtype=np.float32)
        for d, w in zip(donors, norm_w):
            centroid += float(w) * d
        if n == 1:
            # With 1 donor, cos(theta) between donor and itself is 1 -> t = 1 -> alpha-scaled lerp
            t = 1.0
        else:
            cos_vals: list[float] = []
            for i in range(n):
                ni = float(np.linalg.norm(deltas[i]))
                if ni < 1e-12:
                    continue
                for j in range(i + 1, n):
                    nj = float(np.linalg.norm(deltas[j]))
                    if nj < 1e-12:
                        continue
                    cos_ij = float(np.sum(deltas[i] * deltas[j]) / (ni * nj))
                    cos_vals.append(max(-1.0, min(1.0, cos_ij)))
            if not cos_vals:
                t = 0.0
            else:
                avg_cos = sum(cos_vals) / len(cos_vals)
                denom = (n - 1) * avg_cos + 1.0
                if abs(denom) < 1e-8 or avg_cos <= 0.0:
                    t = 0.0
                else:
                    t = max(0.0, min(1.0, (n * avg_cos) / denom))
        eff_alpha = alpha * t
        out = (1.0 - eff_alpha) * a + eff_alpha * centroid

    else:
        raise ValueError(f"Unknown merge method: {method}")

    if norm_clamp:
        norms = [float(np.linalg.norm(a))] + [float(np.linalg.norm(d)) for d in donors]
        lo, hi = min(norms), max(norms)
        out_norm = float(np.linalg.norm(out))
        if out_norm > 1e-12:
            if out_norm > hi:
                out = out * np.float32(hi / out_norm)
            elif out_norm < lo:
                out = out * np.float32(lo / out_norm)

    return out.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Operation 1: Checkpoint Merge
# ---------------------------------------------------------------------------

def run_checkpoint_merge(cfg: dict[str, Any]) -> dict[str, Any]:
    method = str(cfg["method"])
    if method not in MERGE_METHODS_BY_ID:
        raise ValueError(f"Unsupported merge method: {method}")

    model_a_path = Path(cfg["model_a"])
    donor_specs = cfg.get("donors") or []
    if not donor_specs and cfg.get("model_b"):
        donor_specs = [{"path": cfg["model_b"], "weight": 1.0}]
    if not donor_specs:
        raise ValueError("At least one donor model (Model B) is required.")

    model_c_path = Path(cfg["model_c"]) if cfg.get("model_c") else None
    vae_path = Path(cfg["vae_path"]) if cfg.get("vae_path") else None
    output_path = Path(cfg["output_path"])
    precision = PRECISION_TO_ST_DTYPE.get(str(cfg.get("precision", "fp16")), "F16")
    global_alpha = float(cfg.get("alpha", 0.5))
    slider_mode = str(cfg.get("slider_mode", "global"))
    easy_weights = cfg.get("easy_weights") or {}
    block_weights_in = cfg.get("block_weights") or {}
    te_weight_in = cfg.get("text_encoder_weight")
    density = float(cfg.get("density", 0.5))
    epsilon = float(cfg.get("epsilon", 0.1))
    gamma = float(cfg.get("gamma", 0.01))
    nuslerp_rowwise = bool(cfg.get("nuslerp_rowwise", False))
    norm_clamp = bool(cfg.get("norm_clamp", False))
    save_metadata = bool(cfg.get("save_metadata", True))
    seed = int(cfg.get("seed", 42))
    job_id = str(cfg.get("job_id", ""))

    emit("progress", percent=1, message="Opening safetensors headers…")

    readers_to_close: list[SafeTensorReader] = []
    try:
        ra = SafeTensorReader(model_a_path)
        readers_to_close.append(ra)
        arch_a = detect_architecture_from_header(ra.header)
        is_sd15 = arch_a["architecture"] == "sd15"

        donor_readers: list[SafeTensorReader] = []
        donor_weights: list[float] = []
        for spec in donor_specs:
            r = SafeTensorReader(Path(spec["path"]))
            readers_to_close.append(r)
            donor_readers.append(r)
            donor_weights.append(float(spec.get("weight", 1.0)))

        rc: Optional[SafeTensorReader] = None
        if model_c_path:
            rc = SafeTensorReader(model_c_path)
            readers_to_close.append(rc)

        rvae: Optional[SafeTensorReader] = None
        vae_key_map: dict[str, str] = {}
        if vae_path:
            rvae = SafeTensorReader(vae_path)
            readers_to_close.append(rvae)
            remap = remap_override_keys(rvae.header, "vae", ra.header, arch_a["architecture"])
            vae_key_map = {dst: src for src, dst in remap["mapping"].items()}

        block_weights, te_weight = resolve_block_weights(
            slider_mode=slider_mode,
            global_alpha=global_alpha,
            easy_weights=easy_weights,
            block_weights=block_weights_in,
            text_encoder_weight=te_weight_in,
            is_sd15=is_sd15,
        )

        # Plan output tensors
        plan: list[tuple[str, list[int], str]] = []
        for key in ra.keys():
            info = ra.info(key)
            dt = info["dtype"]
            out_dt = precision if dt in FLOAT_ST_DTYPES else dt
            plan.append((key, list(info["shape"]), out_dt))

        metadata: dict[str, str] = {}
        if save_metadata:
            metadata["plinth_merge_recipe"] = json.dumps({
                "tool": "Plinth Merge Phase 1",
                "method": method,
                "architecture": arch_a["architecture"],
                "model_a": model_a_path.name,
                "donors": [{"name": Path(s["path"]).name, "weight": float(s.get("weight", 1.0))} for s in donor_specs],
                "model_c": model_c_path.name if model_c_path else None,
                "vae": vae_path.name if vae_path else None,
                "alpha": global_alpha,
                "slider_mode": "global" if is_sd15 else slider_mode,
                "block_weights": block_weights if not is_sd15 else None,
                "text_encoder_weight": te_weight,
                "precision": precision,
                "density": density,
                "epsilon": epsilon,
                "gamma": gamma,
                "nuslerp_rowwise": nuslerp_rowwise,
                "norm_clamp": norm_clamp,
            })

        total = len(plan)
        merged_count = 0
        unmatched_count = 0
        vae_replaced_count = 0
        passthrough_count = 0
        t0 = time.monotonic()

        with StreamSafetensorsWriter(output_path, plan, metadata=metadata if save_metadata else None, job_id=job_id) as writer:
            for idx, (key, shape, out_dt) in enumerate(plan):
                check_cancelled()

                # Optional VAE swap takes precedence for first_stage_model.* keys
                if rvae is not None and key in vae_key_map:
                    src_k = vae_key_map[key]
                    if rvae.info(src_k)["dtype"] in FLOAT_ST_DTYPES:
                        arr = rvae.read_f32(src_k)
                        writer.write_raw(key, f32_to_raw(arr, out_dt))
                    else:
                        writer.write_raw(key, rvae.read_raw(src_k))
                    vae_replaced_count += 1
                else:
                    info_a = ra.info(key)
                    dt_a = info_a["dtype"]
                    # Non-float tensors or fp8 scale tensors pass through untouched
                    if dt_a not in FLOAT_ST_DTYPES or key.endswith((".scale_weight", ".scale_input", ".weight_scale")):
                        writer.write_raw(key, ra.read_raw(key))
                        passthrough_count += 1
                    else:
                        slot = classify_sdxl_key(key)
                        if slot == "VAE":
                            key_alpha = 0.0 if rvae is not None else global_alpha
                        elif slot in ("TE", "BASE"):
                            # BASE == CLIP-L / CLIP-G text encoders (SuperMerger / Neo Merger).
                            # In 20 Blocks mode the BASE slider is the text-encoder weight;
                            # Easy / Global modes keep the dedicated Text Encoders slider.
                            key_alpha = (
                                block_weights.get("BASE", te_weight)
                                if slider_mode == "blocks" and not is_sd15
                                else te_weight
                            )
                        elif slot in block_weights:
                            key_alpha = block_weights[slot]
                        else:
                            key_alpha = global_alpha

                        # Gather compatible donors (matching key + shape + float dtype)
                        avail_donors: list[np.ndarray] = []
                        avail_weights: list[float] = []
                        for rd, dw in zip(donor_readers, donor_weights):
                            if key in rd and rd.info(key)["shape"] == shape and rd.info(key)["dtype"] in FLOAT_ST_DTYPES:
                                avail_donors.append(rd.read_f32(key))
                                avail_weights.append(dw)

                        c_arr: Optional[np.ndarray] = None
                        if rc is not None and key in rc and rc.info(key)["shape"] == shape and rc.info(key)["dtype"] in FLOAT_ST_DTYPES:
                            c_arr = rc.read_f32(key)

                        a_arr = ra.read_f32(key)
                        if not avail_donors or (MERGE_METHODS_BY_ID[method]["requires_model_c"] and c_arr is None):
                            # Keep Model A's tensor cleanly and count as unmatched
                            writer.write_raw(key, f32_to_raw(a_arr, out_dt))
                            unmatched_count += 1
                        else:
                            merged = merge_tensor(
                                method=method,
                                a=a_arr,
                                donors=avail_donors,
                                donor_weights=avail_weights,
                                alpha=key_alpha,
                                c=c_arr,
                                density=density,
                                epsilon=epsilon,
                                gamma=gamma,
                                nuslerp_rowwise=nuslerp_rowwise,
                                norm_clamp=norm_clamp,
                                key=key,
                                seed=seed,
                            )
                            writer.write_raw(key, f32_to_raw(merged, out_dt))
                            merged_count += 1

                if (idx + 1) % 25 == 0 or idx + 1 == total:
                    pct = int(5 + 93 * ((idx + 1) / max(1, total)))
                    emit("progress", percent=pct, message=f"Merging tensors ({idx + 1}/{total})…")

            output_bytes = writer.finish()

        elapsed = round(time.monotonic() - t0, 2)
        return {
            "output_path": str(output_path),
            "output_filename": output_path.name,
            "output_size_bytes": output_bytes,
            "architecture": arch_a["architecture"],
            "method": method,
            "precision": precision,
            "total_tensors": total,
            "merged_tensors": merged_count,
            "unmatched_tensors": unmatched_count,
            "vae_replaced_tensors": vae_replaced_count,
            "passthrough_tensors": passthrough_count,
            "elapsed_seconds": elapsed,
        }
    finally:
        for r in readers_to_close:
            r.close()


# ---------------------------------------------------------------------------
# LoRA / DoRA / LoKr Key Resolution & Delta Computation
# ---------------------------------------------------------------------------

def _build_checkpoint_key_index(ckpt_keys: list[str]) -> dict[str, str]:
    """Build a normalized lookup index from Kohya / PEFT / diffusers LoRA base names to checkpoint weight keys."""
    index: dict[str, str] = {}
    for k in ckpt_keys:
        if not k.endswith(".weight"):
            continue
        base = k[:-len(".weight")]
        index[base] = k
        # Underscore-flattened form for Kohya matching
        if base.startswith("model.diffusion_model."):
            sub = base[len("model.diffusion_model."):]
            index["lora_unet_" + sub.replace(".", "_")] = k
            index["unet." + sub] = k
            index["base_model.model." + sub] = k
        elif base.startswith("conditioner.embedders.0.transformer."):
            sub = base[len("conditioner.embedders.0.transformer."):]
            index["lora_te1_" + sub.replace(".", "_")] = k
            index["lora_te_" + sub.replace(".", "_")] = k
            index["text_encoder." + sub] = k
        elif base.startswith("conditioner.embedders.1.model."):
            sub = base[len("conditioner.embedders.1.model."):]
            index["lora_te2_" + sub.replace(".", "_")] = k
            index["text_encoder_2." + sub] = k
        elif base.startswith("conditioner.embedders.1.transformer."):
            sub = base[len("conditioner.embedders.1.transformer."):]
            index["lora_te2_" + sub.replace(".", "_")] = k
            index["text_encoder_2." + sub] = k
        elif base.startswith("cond_stage_model.transformer."):
            sub = base[len("cond_stage_model.transformer."):]
            index["lora_te_" + sub.replace(".", "_")] = k
            index["text_encoder." + sub] = k
    return index


LORA_SUFFIXES = (
    ".lora_down.weight",
    ".lora_up.weight",
    ".lora_mid.weight",
    ".lora_A.weight",
    ".lora_B.weight",
    ".alpha",
    ".dora_scale",
    ".lokr_w1",
    ".lokr_w2",
    ".lokr_w1_a",
    ".lokr_w1_b",
    ".lokr_w2_a",
    ".lokr_w2_b",
    ".lokr_t2",
    ".lokr_t1",
)


def parse_lora_groups(lora_keys: list[str]) -> dict[str, dict[str, str]]:
    """Group LoRA/DoRA/LoKr tensor keys by their logical module prefix."""
    groups: dict[str, dict[str, str]] = {}
    for k in lora_keys:
        matched_suffix = None
        for suf in LORA_SUFFIXES:
            if k.endswith(suf):
                matched_suffix = suf
                break
        if matched_suffix is None:
            continue
        prefix = k[:-len(matched_suffix)]
        slot = matched_suffix.lstrip(".")
        groups.setdefault(prefix, {})[slot] = k
    return groups


def _compute_lora_delta(
    reader: SafeTensorReader,
    parts: dict[str, str],
    target_shape: list[int],
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute (delta_w, optional_dora_scale) for a standard LoRA, DoRA, or LoKr module."""
    dora_scale = reader.read_f32(parts["dora_scale"]) if "dora_scale" in parts else None

    # Standard Kohya or PEFT LoRA
    down_key = parts.get("lora_down.weight") or parts.get("lora_A.weight")
    up_key = parts.get("lora_up.weight") or parts.get("lora_B.weight")
    if down_key and up_key:
        down = reader.read_f32(down_key)
        up = reader.read_f32(up_key)
        rank = int(down.shape[0])
        alpha_val = float(reader.read_f32(parts["alpha"]).reshape(-1)[0]) if "alpha" in parts else float(rank)
        scale = alpha_val / max(1, rank)

        if "lora_mid.weight" in parts:
            # Tucker decomposition for Conv2d
            mid = reader.read_f32(parts["lora_mid.weight"])
            # mid: (r_out, r_in, kh, kw), down: (r_in, c_in, 1, 1), up: (c_out, r_out, 1, 1)
            up_2d = up.reshape(up.shape[0], up.shape[1])
            down_2d = down.reshape(down.shape[0], down.shape[1])
            delta = np.einsum("oi,ijhw,jc->ochw", up_2d, mid, down_2d)
        elif up.ndim == 4 and down.ndim == 4:
            # Conv2d LoRA: up (c_out, r, 1, 1), down (r, c_in, kh, kw)
            up_2d = up.reshape(up.shape[0], up.shape[1])
            down_flat = down.reshape(down.shape[0], -1)
            delta = (up_2d @ down_flat).reshape(target_shape)
        else:
            delta = (up @ down).reshape(target_shape)

        return (delta * np.float32(scale)).astype(np.float32), dora_scale

    # LoKr (Kronecker product)
    if any(k in parts for k in ("lokr_w1", "lokr_w1_a")) and any(k in parts for k in ("lokr_w2", "lokr_w2_a")):
        if "lokr_w1" in parts:
            w1 = reader.read_f32(parts["lokr_w1"])
        else:
            w1 = reader.read_f32(parts["lokr_w1_a"]) @ reader.read_f32(parts["lokr_w1_b"])

        if "lokr_w2" in parts:
            w2 = reader.read_f32(parts["lokr_w2"])
            rank = w2.shape[0]
        else:
            w2_a = reader.read_f32(parts["lokr_w2_a"])
            w2_b = reader.read_f32(parts["lokr_w2_b"])
            rank = w2_a.shape[1]
            w2 = w2_a @ w2_b

        if "alpha" in parts:
            alpha_val = float(reader.read_f32(parts["alpha"]).reshape(-1)[0])
            scale = alpha_val / max(1, rank)
        else:
            scale = 1.0

        delta = np.kron(w1, w2).reshape(target_shape)
        return (delta * np.float32(scale)).astype(np.float32), dora_scale

    raise ValueError(f"Unrecognized LoRA module parts: {list(parts.keys())}")


# ---------------------------------------------------------------------------
# Operation 2: LoRA Bake-in (LoRA -> Checkpoint, with Dry Run)
# ---------------------------------------------------------------------------

def run_lora_bake(cfg: dict[str, Any]) -> dict[str, Any]:
    ckpt_path = Path(cfg["checkpoint_path"])
    lora_path = Path(cfg["lora_path"])
    # Read a canonical-key copy when the LoRA uses flattened transformers-5 CLIP-L keys.
    lora_path = canonical_lora_path_for_load(lora_path)
    dry_run = bool(cfg.get("dry_run", False))
    output_path = Path(cfg["output_path"]) if cfg.get("output_path") else None
    vae_path = Path(cfg["vae_path"]) if cfg.get("vae_path") else None
    precision = PRECISION_TO_ST_DTYPE.get(str(cfg.get("precision", "fp16")), "F16")
    strength = float(cfg.get("strength", 1.0))
    slider_mode = str(cfg.get("slider_mode", "global"))
    easy_weights = cfg.get("easy_weights") or {}
    block_weights_in = cfg.get("block_weights") or {}
    te_weight_in = cfg.get("text_encoder_weight")
    save_metadata = bool(cfg.get("save_metadata", True))
    job_id = str(cfg.get("job_id", ""))

    readers: list[SafeTensorReader] = []
    try:
        rckpt = SafeTensorReader(ckpt_path)
        rlora = SafeTensorReader(lora_path)
        readers.extend([rckpt, rlora])

        ckpt_arch = detect_architecture_from_header(rckpt.header)
        lora_arch = detect_architecture_from_header(rlora.header)
        is_sd15 = ckpt_arch["architecture"] == "sd15"

        key_index = _build_checkpoint_key_index(rckpt.keys())
        lora_groups = parse_lora_groups(rlora.keys())

        matched: dict[str, tuple[str, dict[str, str]]] = {}
        unmatched_prefixes: list[str] = []
        for prefix, parts in lora_groups.items():
            # Try direct match or normalized prefix without leading base_model.model.
            candidates = [prefix]
            if prefix.startswith("base_model.model."):
                candidates.append(prefix[len("base_model.model."):])
            target_key = None
            for cand in candidates:
                if cand in key_index:
                    target_key = key_index[cand]
                    break
            if target_key:
                matched[target_key] = (prefix, parts)
            else:
                unmatched_prefixes.append(prefix)

        if dry_run:
            est_bytes = sum(
                int(np.prod(info["shape"])) * DTYPE_BYTES[precision if info["dtype"] in FLOAT_ST_DTYPES else info["dtype"]]
                for info in rckpt.tensors.values()
            )
            return {
                "dry_run": True,
                "checkpoint_architecture": ckpt_arch["architecture"],
                "lora_format": lora_arch.get("lora_format") or "kohya",
                "total_lora_modules": len(lora_groups),
                "matched_modules": len(matched),
                "unmatched_modules": len(unmatched_prefixes),
                "matched_sample": list(matched.keys())[:10],
                "unmatched_sample": unmatched_prefixes[:10],
                "estimated_output_bytes": est_bytes,
            }

        if output_path is None:
            raise ValueError("output_path is required when dry_run is False.")

        rvae: Optional[SafeTensorReader] = None
        vae_key_map: dict[str, str] = {}
        if vae_path:
            rvae = SafeTensorReader(vae_path)
            readers.append(rvae)
            remap = remap_override_keys(rvae.header, "vae", rckpt.header, ckpt_arch["architecture"])
            vae_key_map = {dst: src for src, dst in remap["mapping"].items()}

        # Resolve per-block multipliers (note: in bake-in, slider values scale the LoRA strength)
        block_weights, te_weight = resolve_block_weights(
            slider_mode=slider_mode,
            global_alpha=strength,
            easy_weights=easy_weights,
            block_weights=block_weights_in,
            text_encoder_weight=te_weight_in,
            is_sd15=is_sd15,
        )

        plan: list[tuple[str, list[int], str]] = []
        for k in rckpt.keys():
            info = rckpt.info(k)
            dt = info["dtype"]
            out_dt = precision if dt in FLOAT_ST_DTYPES else dt
            plan.append((k, list(info["shape"]), out_dt))

        metadata: dict[str, str] = {}
        if save_metadata:
            metadata["plinth_merge_recipe"] = json.dumps({
                "tool": "Plinth LoRA Bake-in",
                "checkpoint": ckpt_path.name,
                "lora": lora_path.name,
                "lora_format": lora_arch.get("lora_format"),
                "strength": strength,
                "slider_mode": "global" if is_sd15 else slider_mode,
                "block_weights": block_weights if not is_sd15 else None,
                "text_encoder_weight": te_weight,
                "precision": precision,
            })

        total = len(plan)
        baked_count = 0
        t0 = time.monotonic()

        with StreamSafetensorsWriter(output_path, plan, metadata=metadata if save_metadata else None, job_id=job_id) as writer:
            for idx, (key, shape, out_dt) in enumerate(plan):
                check_cancelled()
                if rvae is not None and key in vae_key_map:
                    src_k = vae_key_map[key]
                    if rvae.info(src_k)["dtype"] in FLOAT_ST_DTYPES:
                        writer.write_raw(key, f32_to_raw(rvae.read_f32(src_k), out_dt))
                    else:
                        writer.write_raw(key, rvae.read_raw(src_k))
                elif key in matched and rckpt.info(key)["dtype"] in FLOAT_ST_DTYPES:
                    prefix, parts = matched[key]
                    slot = classify_sdxl_key(key)
                    if slot in ("TE", "BASE"):
                        # BASE == text encoders (SuperMerger / Neo Merger mapping)
                        eff_strength = (
                            block_weights.get("BASE", te_weight)
                            if slider_mode == "blocks" and not is_sd15
                            else te_weight
                        )
                    elif slot in block_weights:
                        eff_strength = block_weights[slot]
                    else:
                        eff_strength = strength

                    w = rckpt.read_f32(key)
                    if eff_strength != 0.0:
                        delta, dora_scale = _compute_lora_delta(rlora, parts, shape)
                        w_new = w + np.float32(eff_strength) * delta
                        if dora_scale is not None:
                            # DoRA magnitude re-normalization along output channel axis (axis 0)
                            axes = tuple(range(1, w_new.ndim))
                            row_norm = np.linalg.norm(w_new, axis=axes, keepdims=True)
                            row_norm = np.maximum(row_norm, np.float32(1e-8))
                            target_mag = dora_scale.reshape(row_norm.shape)
                            # Interpolate DoRA re-norm smoothly when eff_strength < 1
                            w_dora = (w_new / row_norm) * target_mag
                            w_new = w_dora if abs(eff_strength) >= 1.0 else (
                                (1.0 - abs(eff_strength)) * w_new + abs(eff_strength) * w_dora
                            )
                        w = w_new
                        baked_count += 1
                    writer.write_raw(key, f32_to_raw(w, out_dt))
                else:
                    info = rckpt.info(key)
                    if info["dtype"] in FLOAT_ST_DTYPES and info["dtype"] != out_dt:
                        writer.write_raw(key, f32_to_raw(rckpt.read_f32(key), out_dt))
                    else:
                        writer.write_raw(key, rckpt.read_raw(key))

                if (idx + 1) % 25 == 0 or idx + 1 == total:
                    pct = int(5 + 93 * ((idx + 1) / max(1, total)))
                    emit("progress", percent=pct, message=f"Baking LoRA ({idx + 1}/{total})…")

            output_bytes = writer.finish()

        return {
            "output_path": str(output_path),
            "output_filename": output_path.name,
            "output_size_bytes": output_bytes,
            "checkpoint_architecture": ckpt_arch["architecture"],
            "lora_format": lora_arch.get("lora_format") or "kohya",
            "matched_modules": len(matched),
            "unmatched_modules": len(unmatched_prefixes),
            "baked_tensors": baked_count,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
    finally:
        for r in readers:
            r.close()


# ---------------------------------------------------------------------------
# Operation 3: LoRA Merge (LoRA + LoRA -> LoRA)
# ---------------------------------------------------------------------------


def _kron_any(w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """Kronecker product matching LyCORIS make_kron (w1 unsqueezed to w2.ndim)."""
    w1 = np.asarray(w1, dtype=np.float32)
    w2 = np.asarray(w2, dtype=np.float32)
    while w1.ndim < w2.ndim:
        w1 = w1[..., None]
    while w2.ndim < w1.ndim:
        w2 = w2[..., None]
    if w1.ndim == 2:
        return np.kron(w1, w2)
    # General n-d Kronecker: interleave axes then reshape
    out = np.multiply.outer(w1, w2)
    # multiply.outer shape = w1.shape + w2.shape; interleave axis i with ndim+i
    nd = w1.ndim
    perm: list[int] = []
    for i in range(nd):
        perm.extend([i, nd + i])
    out = out.transpose(perm)
    shape = [w1.shape[i] * w2.shape[i] for i in range(nd)]
    return out.reshape(shape).astype(np.float32)


def _module_kind(parts: dict[str, str]) -> Optional[str]:
    if (parts.get("lora_down.weight") or parts.get("lora_A.weight")) and (
        parts.get("lora_up.weight") or parts.get("lora_B.weight")
    ):
        return "lora"
    if any(k in parts for k in ("lokr_w1", "lokr_w1_a")) and any(
        k in parts for k in ("lokr_w2", "lokr_w2_a", "lokr_t2")
    ):
        return "lokr"
    return None


def reconstruct_module_delta(
    reader: "SafeTensorReader",
    parts: dict[str, str],
) -> tuple[np.ndarray, Optional[np.ndarray], int, str]:
    """Reconstruct a module's exact dense FP32 delta (alpha/rank already applied).

    Returns (delta, dora_scale, rank, kind). Supports standard LoRA / LoCon,
    Tucker LoCon (lora_mid), DoRA, and LoKr (full, factorized, conv, Tucker t2).
    """
    kind = _module_kind(parts)
    dora_scale = reader.read_f32(parts["dora_scale"]) if "dora_scale" in parts else None

    if kind == "lora":
        down = reader.read_f32(parts.get("lora_down.weight") or parts["lora_A.weight"])
        up = reader.read_f32(parts.get("lora_up.weight") or parts["lora_B.weight"])
        rank = int(down.shape[0])
        alpha_val = float(reader.read_f32(parts["alpha"]).reshape(-1)[0]) if "alpha" in parts else float(rank)
        scale = alpha_val / max(1, rank)
        if "lora_mid.weight" in parts:
            mid = reader.read_f32(parts["lora_mid.weight"])
            up_2d = up.reshape(up.shape[0], up.shape[1])
            down_2d = down.reshape(down.shape[0], down.shape[1])
            if mid.ndim == 3:  # conv1d Tucker: (r_out, r_in, k)
                delta = np.einsum("oi,ijk,jc->ock", up_2d, mid, down_2d)
            else:
                delta = np.einsum("oi,ijhw,jc->ochw", up_2d, mid, down_2d)
        elif up.ndim >= 3 and down.ndim >= 3:
            up_2d = up.reshape(up.shape[0], up.shape[1])
            down_flat = down.reshape(down.shape[0], -1)
            delta = (up_2d @ down_flat).reshape((up.shape[0],) + tuple(down.shape[1:]))
        else:
            delta = up @ down
        return (delta * np.float32(scale)).astype(np.float32), dora_scale, rank, kind

    if kind == "lokr":
        if "lokr_w1" in parts:
            w1 = reader.read_f32(parts["lokr_w1"])
        elif "lokr_t1" in parts and "lokr_w1_a" in parts and "lokr_w1_b" in parts:
            w1 = np.einsum(
                "ij...,ip,jr->pr...",
                reader.read_f32(parts["lokr_t1"]),
                reader.read_f32(parts["lokr_w1_a"]),
                reader.read_f32(parts["lokr_w1_b"]),
            )
        else:
            w1 = reader.read_f32(parts["lokr_w1_a"]) @ reader.read_f32(parts["lokr_w1_b"])

        if "lokr_w2" in parts:
            w2 = reader.read_f32(parts["lokr_w2"])
            rank = int(w2.shape[0])
        elif "lokr_t2" in parts:
            w2_a = reader.read_f32(parts["lokr_w2_a"])
            w2_b = reader.read_f32(parts["lokr_w2_b"])
            t2 = reader.read_f32(parts["lokr_t2"])
            rank = int(w2_a.shape[0])
            w2 = np.einsum("ij...,ip,jr->pr...", t2, w2_a, w2_b)
        else:
            w2_a = reader.read_f32(parts["lokr_w2_a"])
            w2_b = reader.read_f32(parts["lokr_w2_b"])
            rank = int(w2_a.shape[1])
            if w2_b.ndim > 2:
                r_, o_ = w2_b.shape[0], w2_b.shape[1]
                w2 = (w2_a @ w2_b.reshape(r_, -1)).reshape((-1, o_) + tuple(w2_b.shape[2:]))
            else:
                w2 = w2_a @ w2_b

        if "alpha" in parts:
            alpha_val = float(reader.read_f32(parts["alpha"]).reshape(-1)[0])
            scale = alpha_val / max(1, rank)
        else:
            scale = 1.0
        delta = _kron_any(w1, w2)
        return (delta * np.float32(scale)).astype(np.float32), dora_scale, max(1, rank), "lokr"

    raise ValueError(f"Unrecognized LoRA module parts: {sorted(parts.keys())}")


def _delta_to_matrix(delta: np.ndarray) -> np.ndarray:
    if delta.ndim <= 1:
        return delta.reshape(1, -1) if delta.ndim == 1 else delta.reshape(1, 1)
    return delta.reshape(delta.shape[0], -1)


def factorize_delta_svd(
    delta: np.ndarray,
    target_rank: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Truncated SVD of a dense delta -> (down, up, rank) with alpha = rank (scale 1).

    Singular values are split evenly (sqrt) between up and down. Linear deltas
    return 2-D factors; conv deltas return (r, in, kh, kw) / (out, r, 1, 1).
    """
    delta = np.asarray(delta, dtype=np.float64)
    mat = _delta_to_matrix(delta)
    u, s, vt = np.linalg.svd(mat, full_matrices=False)
    limit = int(min(mat.shape))
    r = int(max(1, min(int(target_rank), limit)))
    # Drop numerically-zero trailing singular values (never below rank 1)
    if s.size:
        tol = float(s[0]) * max(mat.shape) * np.finfo(np.float32).eps
        nz = int(np.sum(s[:r] > tol))
        r = max(1, nz) if s[0] > 0 else 1
    sq = np.sqrt(np.maximum(s[:r], 0.0))
    up = (u[:, :r] * sq[None, :]).astype(np.float32)
    down = (sq[:, None] * vt[:r, :]).astype(np.float32)
    if delta.ndim >= 3:
        up = up.reshape((delta.shape[0], r) + (1,) * (delta.ndim - 2))
        down = down.reshape((r,) + tuple(delta.shape[1:]))
    return down, up, r


def _scale_single_module(
    reader: "SafeTensorReader",
    prefix: str,
    parts: dict[str, str],
    weight: float,
    precision: str,
) -> dict[str, tuple[np.ndarray, str]]:
    """Copy a module that only one input defines, scaling its delta by `weight`."""
    out: dict[str, tuple[np.ndarray, str]] = {}
    kind = _module_kind(parts)
    raw = {slot: reader.read_f32(k) for slot, k in parts.items()}
    if kind == "lora":
        down_slot = "lora_down.weight" if "lora_down.weight" in parts else "lora_A.weight"
        up_slot = "lora_up.weight" if "lora_up.weight" in parts else "lora_B.weight"
        down = raw[down_slot]
        rank = int(down.shape[0])
        alpha_val = float(raw["alpha"].reshape(-1)[0]) if "alpha" in raw else float(rank)
        eff = float(weight) * (alpha_val / max(1, rank))
        out[f"{prefix}.lora_down.weight"] = ((down * np.float32(eff)).astype(np.float32), precision)
        out[f"{prefix}.lora_up.weight"] = (raw[up_slot].astype(np.float32), precision)
        if "lora_mid.weight" in raw:
            out[f"{prefix}.lora_mid.weight"] = (raw["lora_mid.weight"].astype(np.float32), precision)
        out[f"{prefix}.alpha"] = (np.array(float(rank), dtype=np.float32), "F32")
    elif kind == "lokr":
        # Scale the delta by folding `weight` into w1 (or its 'a' factor).
        w1_slot = "lokr_w1" if "lokr_w1" in raw else "lokr_w1_a"
        for slot, arr in raw.items():
            a = arr.astype(np.float32)
            if slot == w1_slot:
                a = (a * np.float32(weight)).astype(np.float32)
            out[f"{prefix}.{slot}"] = (a, "F32" if slot == "alpha" else precision)
    else:
        raise ValueError(f"Unrecognized LoRA module parts: {sorted(parts.keys())}")
    if "dora_scale" in raw and f"{prefix}.dora_scale" not in out:
        out[f"{prefix}.dora_scale"] = (raw["dora_scale"].astype(np.float32), precision)
    return out


def run_lora_merge(cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge two (or more) LoRAs module-by-module via exact dense FP32 deltas.

    Modules present in only one input are copied with that input's weight applied
    (keeping lora_mid / dora_scale / LoKr tensors). Modules present in several
    inputs are reconstructed as dense deltas (LoRA, Tucker lora_mid, DoRA, LoKr),
    blended as sum(w_i * delta_i), and re-factorized with truncated SVD at a rank
    large enough to represent the sum exactly (sum of contributing ranks, unless
    cfg['target_rank'] is set).
    """
    sources: list[tuple[Path, float]] = [
        (Path(cfg["lora_a"]), float(cfg.get("weight_a", 0.5))),
        (Path(cfg["lora_b"]), float(cfg.get("weight_b", 0.5))),
    ]
    for extra in cfg.get("extra_loras") or []:
        sources.append((Path(extra["path"]), float(extra.get("weight", 1.0))))
    output_path = Path(cfg["output_path"])
    precision = PRECISION_TO_ST_DTYPE.get(str(cfg.get("precision", "fp16")), "F16")
    save_metadata = bool(cfg.get("save_metadata", True))
    job_id = str(cfg.get("job_id", ""))
    target_rank_cfg = cfg.get("target_rank")
    target_rank_cfg = int(target_rank_cfg) if target_rank_cfg not in (None, "", 0) else None

    warnings: list[str] = []

    def warn(msg: str) -> None:
        warnings.append(msg)
        emit("log", message=f"WARNING: {msg}")

    t0 = time.monotonic()
    readers: list[SafeTensorReader] = []
    try:
        for p, _w in sources:
            # Read a canonical-key copy when a LoRA uses flattened transformers-5 CLIP-L keys,
            # so modules from mixed-spelling inputs line up and the output uses canonical names.
            readers.append(SafeTensorReader(canonical_lora_path_for_load(p)))
        groups = [parse_lora_groups(r.keys()) for r in readers]
        all_prefixes = sorted(set().union(*[set(g.keys()) for g in groups]))

        # Keys that belong to no recognized LoRA module: keep them (from the first
        # input that has them) and warn instead of silently dropping.
        grouped_keys: set[str] = set()
        for g in groups:
            for parts in g.values():
                grouped_keys.update(parts.values())

        out_tensors: dict[str, tuple[np.ndarray, str]] = {}
        merged_count = 0
        single_count = 0

        for idx, prefix in enumerate(all_prefixes):
            check_cancelled()
            contributors: list[tuple[int, dict[str, str], float]] = []
            for si, g in enumerate(groups):
                parts = g.get(prefix)
                if parts:
                    contributors.append((si, parts, sources[si][1]))

            if len(contributors) == 1:
                si, parts, w = contributors[0]
                try:
                    out_tensors.update(_scale_single_module(readers[si], prefix, parts, w, precision))
                    single_count += 1
                except Exception as exc:  # exotic / incomplete module
                    warn(f"Module '{prefix}' in {sources[si][0].name} could not be merged ({exc}); tensors kept unscaled.")
                    for slot, k in parts.items():
                        out_tensors[k] = (readers[si].read_f32(k), "F32" if slot == "alpha" else precision)
                    single_count += 1
            else:
                deltas: list[np.ndarray] = []
                weights: list[float] = []
                ranks: list[int] = []
                doras: list[tuple[Optional[np.ndarray], float, str]] = []
                ok = True
                for si, parts, w in contributors:
                    try:
                        d, dora, rank, _kind = reconstruct_module_delta(readers[si], parts)
                    except Exception as exc:
                        warn(
                            f"Module '{prefix}' in {sources[si][0].name} has an unsupported tensor set "
                            f"{sorted(parts.keys())} ({exc}); skipped from the blend."
                        )
                        ok = False
                        continue
                    if deltas and d.shape != deltas[0].shape:
                        warn(
                            f"Module '{prefix}': incompatible delta shapes {tuple(d.shape)} in "
                            f"{sources[si][0].name} vs {tuple(deltas[0].shape)}; skipped from the blend."
                        )
                        ok = False
                        continue
                    deltas.append(d)
                    weights.append(float(w))
                    ranks.append(int(rank))
                    doras.append((dora, float(w), sources[si][0].name))

                if not deltas:
                    si, parts, _w = contributors[0]
                    warn(f"Module '{prefix}' could not be reconstructed from any input; kept from {sources[si][0].name}.")
                    for slot, k in parts.items():
                        out_tensors[k] = (readers[si].read_f32(k), "F32" if slot == "alpha" else precision)
                    single_count += 1
                elif len(deltas) == 1:
                    # Only one usable contributor after skipping incompatible ones
                    down, up, new_rank = factorize_delta_svd(deltas[0] * np.float32(weights[0]), max(1, ranks[0]))
                    out_tensors[f"{prefix}.lora_down.weight"] = (down, precision)
                    out_tensors[f"{prefix}.lora_up.weight"] = (up, precision)
                    out_tensors[f"{prefix}.alpha"] = (np.array(float(new_rank), dtype=np.float32), "F32")
                    single_count += 1
                else:
                    blended = np.zeros_like(deltas[0], dtype=np.float32)
                    for d, w in zip(deltas, weights):
                        blended += np.float32(w) * d
                    if target_rank_cfg is not None:
                        target = target_rank_cfg
                    else:
                        target = max(1, sum(ranks))
                    down, up, new_rank = factorize_delta_svd(blended, target)
                    out_tensors[f"{prefix}.lora_down.weight"] = (down, precision)
                    out_tensors[f"{prefix}.lora_up.weight"] = (up, precision)
                    out_tensors[f"{prefix}.alpha"] = (np.array(float(new_rank), dtype=np.float32), "F32")
                    merged_count += 1

                # DoRA magnitude vectors
                present = [(d, w, name) for d, w, name in doras if d is not None]
                if present and deltas:
                    if len(present) < len(doras):
                        missing = [name for d, _w, name in doras if d is None]
                        warn(
                            f"Module '{prefix}': dora_scale present in only some inputs (missing in "
                            f"{', '.join(missing)}); kept the available dora_scale."
                        )
                    shapes = {tuple(d.shape) for d, _w, _n in present}
                    if len(shapes) == 1:
                        wsum = sum(abs(w) for _d, w, _n in present)
                        if wsum > 0:
                            blended_dora = sum(abs(w) * d for d, w, _n in present) / np.float32(wsum)
                        else:
                            blended_dora = sum(d for d, _w, _n in present) / np.float32(len(present))
                        out_tensors[f"{prefix}.dora_scale"] = (np.asarray(blended_dora, dtype=np.float32), precision)
                    else:
                        warn(
                            f"Module '{prefix}': dora_scale shapes differ {sorted(shapes)}; "
                            f"kept dora_scale from {present[0][2]}."
                        )
                        out_tensors[f"{prefix}.dora_scale"] = (present[0][0].astype(np.float32), precision)

            if (idx + 1) % 25 == 0 or idx + 1 == len(all_prefixes):
                pct = int(10 + 75 * ((idx + 1) / max(1, len(all_prefixes))))
                emit("progress", percent=pct, message=f"Merging LoRA modules ({idx + 1}/{len(all_prefixes)})…")

        # Preserve unrecognized tensors rather than dropping them silently
        seen_extra: set[str] = set()
        for si, r in enumerate(readers):
            for k in r.keys():
                if k in grouped_keys or k in seen_extra or k in out_tensors:
                    continue
                seen_extra.add(k)
                if r.info(k)["dtype"] in FLOAT_ST_DTYPES:
                    out_tensors[k] = (r.read_f32(k), precision)
                    warn(f"Unrecognized LoRA tensor '{k}' in {sources[si][0].name}; copied through unchanged.")

        plan = [(k, list(arr.shape), dt) for k, (arr, dt) in out_tensors.items()]
        metadata: dict[str, str] = {}
        if save_metadata:
            metadata["ss_network_module"] = "networks.lora"
            recipe: dict[str, Any] = {
                "tool": "Plinth LoRA Merge",
                "lora_a": sources[0][0].name,
                "weight_a": sources[0][1],
                "lora_b": sources[1][0].name,
                "weight_b": sources[1][1],
                "precision": precision,
            }
            if len(sources) > 2:
                recipe["extra_loras"] = [{"lora": p.name, "weight": w} for p, w in sources[2:]]
            metadata["plinth_merge_recipe"] = json.dumps(recipe)

        with StreamSafetensorsWriter(output_path, plan, metadata=metadata if save_metadata else None, job_id=job_id) as writer:
            for k, (arr, dt) in out_tensors.items():
                writer.write_raw(k, f32_to_raw(arr, dt))
            output_bytes = writer.finish()
    finally:
        for r in readers:
            r.close()

    return {
        "output_path": str(output_path),
        "output_filename": output_path.name,
        "output_size_bytes": output_bytes,
        "merged_modules": merged_count,
        "single_side_modules": single_count,
        "total_tensors": len(plan),
        "warnings": warnings,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Operation 4: LoRA Extract (Checkpoint - Base -> LoRA via SVD)
# ---------------------------------------------------------------------------

def _ckpt_key_to_kohya_lora_prefix(key: str) -> Optional[str]:
    if not key.endswith(".weight"):
        return None
    base = key[:-len(".weight")]
    if base.startswith("model.diffusion_model."):
        return "lora_unet_" + base[len("model.diffusion_model."):].replace(".", "_")
    if base.startswith("conditioner.embedders.0.transformer."):
        return "lora_te1_" + base[len("conditioner.embedders.0.transformer."):].replace(".", "_")
    if base.startswith("conditioner.embedders.1.model."):
        return "lora_te2_" + base[len("conditioner.embedders.1.model."):].replace(".", "_")
    if base.startswith("conditioner.embedders.1.transformer."):
        return "lora_te2_" + base[len("conditioner.embedders.1.transformer."):].replace(".", "_")
    if base.startswith("cond_stage_model.transformer."):
        return "lora_te_" + base[len("cond_stage_model.transformer."):].replace(".", "_")
    return None


def run_lora_extract(cfg: dict[str, Any]) -> dict[str, Any]:
    finetuned_path = Path(cfg["finetuned_path"])
    base_path = Path(cfg["base_path"])
    output_path = Path(cfg["output_path"])
    rank = max(1, int(cfg.get("rank", 16)))
    conv_rank = max(1, int(cfg.get("conv_rank", 8)))
    clamp = float(cfg.get("clamp", 0.99))
    include_te = bool(cfg.get("include_text_encoders", True))
    precision = PRECISION_TO_ST_DTYPE.get(str(cfg.get("precision", "fp16")), "F16")
    job_id = str(cfg.get("job_id", ""))

    t0 = time.monotonic()
    with SafeTensorReader(finetuned_path) as rf, SafeTensorReader(base_path) as rb:
        candidates: list[str] = []
        for k in rf.keys():
            if k not in rb:
                continue
            if not k.endswith(".weight"):
                continue
            if rf.info(k)["shape"] != rb.info(k)["shape"]:
                continue
            if rf.info(k)["dtype"] not in FLOAT_ST_DTYPES or rb.info(k)["dtype"] not in FLOAT_ST_DTYPES:
                continue
            slot = classify_sdxl_key(k)
            if slot == "VAE" or slot == "OTHER":
                continue
            if slot in ("TE", "BASE") and not include_te:
                continue
            ndim = len(rf.info(k)["shape"])
            if ndim not in (2, 4):
                continue
            if _ckpt_key_to_kohya_lora_prefix(k) is None:
                continue
            candidates.append(k)

        out_tensors: dict[str, tuple[np.ndarray, str]] = {}
        extracted_modules = 0

        for idx, k in enumerate(candidates):
            check_cancelled()
            prefix = _ckpt_key_to_kohya_lora_prefix(k)
            if prefix is None:
                continue
            wf = rf.read_f32(k)
            wb = rb.read_f32(k)
            diff = wf - wb
            if float(np.max(np.abs(diff))) < 1e-7:
                continue

            is_conv = diff.ndim == 4
            orig_shape = diff.shape
            if is_conv:
                c_out, c_in, kh, kw = orig_shape
                mat = diff.reshape(c_out, c_in * kh * kw)
                r = min(conv_rank, mat.shape[0], mat.shape[1])
            else:
                mat = diff
                r = min(rank, mat.shape[0], mat.shape[1])

            u, s, vh = np.linalg.svd(mat, full_matrices=False)
            u_r = u[:, :r]
            s_r = s[:r]
            vh_r = vh[:r, :]

            sqrt_s = np.sqrt(np.maximum(s_r, 0.0)).astype(np.float32)
            up = u_r * sqrt_s[None, :]
            down = sqrt_s[:, None] * vh_r

            if 0.0 < clamp < 1.0:
                hi_u = float(np.quantile(np.abs(up), clamp))
                hi_d = float(np.quantile(np.abs(down), clamp))
                if hi_u > 0:
                    up = np.clip(up, -hi_u, hi_u)
                if hi_d > 0:
                    down = np.clip(down, -hi_d, hi_d)

            if is_conv:
                c_out, c_in, kh, kw = orig_shape
                up = up.reshape(c_out, r, 1, 1)
                down = down.reshape(r, c_in, kh, kw)

            out_tensors[f"{prefix}.lora_down.weight"] = (down.astype(np.float32), precision)
            out_tensors[f"{prefix}.lora_up.weight"] = (up.astype(np.float32), precision)
            out_tensors[f"{prefix}.alpha"] = (np.array(float(r), dtype=np.float32), "F32")
            extracted_modules += 1

            if (idx + 1) % 10 == 0 or idx + 1 == len(candidates):
                pct = int(5 + 88 * ((idx + 1) / max(1, len(candidates))))
                emit("progress", percent=pct, message=f"Extracting SVD LoRA ({idx + 1}/{len(candidates)})…")

        if not out_tensors:
            raise ValueError("No differing UNet/Text-Encoder weights found between the two checkpoints.")

        plan = [(k, list(arr.shape), dt) for k, (arr, dt) in out_tensors.items()]
        metadata = {
            "ss_network_module": "networks.lora",
            "ss_network_dim": str(rank),
            "ss_network_alpha": str(rank),
            "plinth_merge_recipe": json.dumps({
                "tool": "Plinth LoRA Extract",
                "finetuned": finetuned_path.name,
                "base": base_path.name,
                "rank": rank,
                "conv_rank": conv_rank,
                "clamp": clamp,
                "include_text_encoders": include_te,
                "precision": precision,
            }),
        }

        with StreamSafetensorsWriter(output_path, plan, metadata=metadata, job_id=job_id) as writer:
            for k, (arr, dt) in out_tensors.items():
                writer.write_raw(k, f32_to_raw(arr, dt))
            output_bytes = writer.finish()

    return {
        "output_path": str(output_path),
        "output_filename": output_path.name,
        "output_size_bytes": output_bytes,
        "extracted_modules": extracted_modules,
        "rank": rank,
        "conv_rank": conv_rank,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Operation 5: Save Current Active Model (Checkpoint + VAE + TE1 + TE2)
# ---------------------------------------------------------------------------

def run_save_active(cfg: dict[str, Any]) -> dict[str, Any]:
    ckpt_path = Path(cfg["checkpoint_path"])
    override_paths = [Path(p) for p in (cfg.get("override_paths") or []) if p]
    dry_run = bool(cfg.get("dry_run", False))
    output_path = Path(cfg["output_path"]) if cfg.get("output_path") else None
    precision_in = str(cfg.get("precision", "auto") or "auto")
    job_id = str(cfg.get("job_id", ""))

    readers: list[SafeTensorReader] = []
    try:
        rckpt = SafeTensorReader(ckpt_path)
        readers.append(rckpt)
        ckpt_arch = detect_architecture_from_header(rckpt.header)
        arch_name = ckpt_arch["architecture"]

        # Classify override modules & enforce at most 1 VAE + 1 TE1 + 1 TE2
        role_readers: dict[str, tuple[SafeTensorReader, dict[str, Any]]] = {}
        override_reports: list[dict[str, Any]] = []
        all_shape_mismatches: list[dict[str, Any]] = []

        for opath in override_paths:
            ro = SafeTensorReader(opath)
            readers.append(ro)
            role_info = detect_module_role_from_header(ro.header)
            role = role_info["role"]
            if role not in {"vae", "te1", "te2"}:
                raise ValueError(
                    f"Could not classify override module '{opath.name}' as VAE, CLIP-L (TE1), or CLIP-G (TE2) "
                    f"(detected: {role})."
                )
            if role == "te2" and arch_name == "sd15":
                raise ValueError(f"Cannot bake CLIP-G (TE2) '{opath.name}' into an SD 1.5 checkpoint.")
            if role in role_readers:
                raise ValueError(
                    f"Multiple {role.upper()} modules selected; select at most one VAE, one CLIP-L (TE1), and one CLIP-G (TE2)."
                )
            remap = remap_override_keys(ro.header, role, rckpt.header, checkpoint_arch=arch_name)
            role_readers[role] = (ro, remap)
            all_shape_mismatches.extend(remap["shape_mismatches"])
            override_reports.append({
                "filename": opath.name,
                "role": role,
                "label": role_info["label"],
                "hidden_size": role_info.get("hidden_size"),
                "layer_count": role_info.get("layer_count"),
                "replaced_keys": len(remap["replaced_keys"]),
                "added_keys": len(remap["added_keys"]),
                "skipped_keys": len(remap["skipped_keys"]),
                "shape_mismatches": len(remap["shape_mismatches"]),
            })

        # Determine dominant checkpoint dtype when precision == "auto"
        if precision_in == "auto":
            dt_bytes: dict[str, int] = {}
            for info in rckpt.tensors.values():
                dt = info["dtype"]
                if dt in FLOAT_ST_DTYPES:
                    dt_bytes[dt] = dt_bytes.get(dt, 0) + int(np.prod(info["shape"])) * DTYPE_BYTES[dt]
            target_dt = max(dt_bytes.items(), key=lambda kv: kv[1])[0] if dt_bytes else "F16"
        else:
            target_dt = PRECISION_TO_ST_DTYPE.get(precision_in, "F16")

        # Build replacement map: dst_key -> (reader, src_key)
        dst_override_map: dict[str, tuple[SafeTensorReader, str]] = {}
        added_keys_ordered: list[tuple[str, SafeTensorReader, str]] = []
        for role, (ro, remap) in role_readers.items():
            for src_k, dst_k in remap["mapping"].items():
                if dst_k in rckpt.tensors:
                    dst_override_map[dst_k] = (ro, src_k)
                else:
                    added_keys_ordered.append((dst_k, ro, src_k))

        plan: list[tuple[str, list[int], str]] = []
        for k in rckpt.keys():
            info = rckpt.info(k)
            dt = info["dtype"]
            out_dt = target_dt if dt in FLOAT_ST_DTYPES else dt
            plan.append((k, list(info["shape"]), out_dt))
        for dst_k, ro, src_k in added_keys_ordered:
            info = ro.info(src_k)
            dt = info["dtype"]
            out_dt = target_dt if dt in FLOAT_ST_DTYPES else dt
            plan.append((dst_k, list(info["shape"]), out_dt))

        est_bytes = sum(int(np.prod(sh)) * DTYPE_BYTES[dt] for _, sh, dt in plan)

        if dry_run:
            return {
                "dry_run": True,
                "checkpoint": ckpt_path.name,
                "architecture": arch_name,
                "target_precision": target_dt,
                "overrides": override_reports,
                "total_replaced_keys": len(dst_override_map),
                "total_added_keys": len(added_keys_ordered),
                "shape_mismatches": all_shape_mismatches[:20],
                "estimated_output_bytes": est_bytes,
            }

        if all_shape_mismatches:
            raise ValueError(
                f"Refusing to assemble checkpoint: {len(all_shape_mismatches)} tensor shape mismatch(es) detected."
            )
        if output_path is None:
            raise ValueError("output_path is required when dry_run is False.")
        if output_path.resolve() == ckpt_path.resolve():
            raise ValueError("Output path must not overwrite the source checkpoint.")

        metadata = dict(rckpt.metadata)
        metadata["plinth_saved_active_model"] = json.dumps({
            "source_checkpoint": ckpt_path.name,
            "overrides": [
                {"filename": r["filename"], "role": r["role"], "replaced_keys": r["replaced_keys"], "added_keys": r["added_keys"]}
                for r in override_reports
            ],
            "precision": target_dt,
        })

        total = len(plan)
        t0 = time.monotonic()
        added_lookup = {dst_k: (ro, src_k) for dst_k, ro, src_k in added_keys_ordered}

        with StreamSafetensorsWriter(output_path, plan, metadata=metadata, job_id=job_id) as writer:
            for idx, (key, _shape, out_dt) in enumerate(plan):
                check_cancelled()
                if key in dst_override_map:
                    ro, src_k = dst_override_map[key]
                    src_dt = ro.info(src_k)["dtype"]
                    if src_dt in FLOAT_ST_DTYPES and src_dt != out_dt:
                        writer.write_raw(key, f32_to_raw(ro.read_f32(src_k), out_dt))
                    else:
                        writer.write_raw(key, ro.read_raw(src_k))
                elif key in added_lookup:
                    ro, src_k = added_lookup[key]
                    src_dt = ro.info(src_k)["dtype"]
                    if src_dt in FLOAT_ST_DTYPES and src_dt != out_dt:
                        writer.write_raw(key, f32_to_raw(ro.read_f32(src_k), out_dt))
                    else:
                        writer.write_raw(key, ro.read_raw(src_k))
                else:
                    src_dt = rckpt.info(key)["dtype"]
                    if src_dt in FLOAT_ST_DTYPES and src_dt != out_dt:
                        writer.write_raw(key, f32_to_raw(rckpt.read_f32(key), out_dt))
                    else:
                        writer.write_raw(key, rckpt.read_raw(key))

                if (idx + 1) % 25 == 0 or idx + 1 == total:
                    pct = int(5 + 93 * ((idx + 1) / max(1, total)))
                    emit("progress", percent=pct, message=f"Assembling checkpoint ({idx + 1}/{total})…")

            output_bytes = writer.finish()

        return {
            "output_path": str(output_path),
            "output_filename": output_path.name,
            "output_size_bytes": output_bytes,
            "architecture": arch_name,
            "precision": target_dt,
            "overrides": override_reports,
            "total_replaced_keys": len(dst_override_map),
            "total_added_keys": len(added_keys_ordered),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
    finally:
        for r in readers:
            r.close()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

OPERATIONS = {
    "checkpoint_merge": run_checkpoint_merge,
    "lora_bake": run_lora_bake,
    "lora_merge": run_lora_merge,
    "lora_extract": run_lora_extract,
    "save_active": run_save_active,
}


def main() -> int:
    if len(sys.argv) < 2:
        emit("error", error="Usage: merge_worker.py <config.json>")
        return 2
    cfg_path = Path(sys.argv[1])
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        op = str(cfg.get("operation") or "")
        if op not in OPERATIONS:
            raise ValueError(f"Unknown merge worker operation: {op}")
        result = OPERATIONS[op](cfg)
        emit("done", result=result)
        return 0
    except CancelledError as exc:
        emit("error", error=str(exc), cancelled=True)
        return 130
    except Exception as exc:
        emit("error", error=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
