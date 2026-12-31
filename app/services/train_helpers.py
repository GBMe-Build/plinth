"""Plinth Native Training Section 3 helpers: Kohya parity, face-weighted loss, Weight EMA,
auto best-epoch face-similarity scoring, and full Kohya/ModelSpec safetensors metadata.

Designed to work cleanly with PyTorch + Pillow alone (and automatically upgrade to OpenCV
YuNet / SFace ONNX when cv2 + models are present on RunPod).
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

from PIL import Image

DEFAULT_CACHED_CAPTION_VARIANTS = 20

YUNET_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_FILENAME = "face_recognition_sface_2021dec.onnx"


# ---------------------------------------------------------------------------
# 1. SDXL add_time_ids & Multi-Chunk / Pad-Token CLIP Conditioning Parity
# ---------------------------------------------------------------------------


def compute_sdxl_time_ids(
    orig_h: int,
    orig_w: int,
    crop_top: int,
    crop_left: int,
    bucket_h: int,
    bucket_w: int,
) -> list[int]:
    """Return Kohya/Stability SDXL micro-conditioning time_ids:
    [orig_h, orig_w, crop_top, crop_left, bucket_h, bucket_w].

    (orig_h, orig_w) are the pre-resize original image dimensions;
    (crop_top, crop_left) are the bucket-space crop offsets;
    (bucket_h, bucket_w) are the target bucket dimensions.
    """
    return [
        int(orig_h),
        int(orig_w),
        int(max(0, crop_top)),
        int(max(0, crop_left)),
        int(bucket_h),
        int(bucket_w),
    ]


def strip_inner_chunk_bos_eos(chunk_hidden_states: Sequence[Any]) -> Any:
    """Concatenate multi-chunk CLIP hidden states while stripping inner BOS/EOS tokens.

    Matches Kohya SDXL multi-chunk layout:
      - 1 chunk  -> [B, 77, D] unchanged
      - N chunks -> [BOS_0, content_0(75), content_1(75), ..., content_{N-1}(75), EOS_{N-1}]
                    shape [B, 75 * N + 2, D]
    """
    import torch

    if not chunk_hidden_states:
        raise ValueError("chunk_hidden_states must be non-empty")
    if len(chunk_hidden_states) == 1:
        return chunk_hidden_states[0]

    parts = [chunk_hidden_states[0][:, :1, :]]
    for chunk in chunk_hidden_states:
        if chunk.shape[1] > 2:
            parts.append(chunk[:, 1:-1, :])
        else:
            parts.append(chunk)
    parts.append(chunk_hidden_states[-1][:, -1:, :])
    return torch.cat(parts, dim=1)


def pad_prompt_embeds_batch(
    pe_list: Sequence[Any],
    pad_token_embed: Any,
) -> Any:
    """Pad variable-length cached CLIP prompt embeddings to a uniform sequence length
    using true CLIP pad-token hidden states (EOS for CLIP-L, pad=0 for CLIP-G) instead of
    zero-padding.

    Args:
        pe_list: Sequence of tensors each of shape [seq_i, D].
        pad_token_embed: Tensor of shape [D] or [1, D] representing the concatenated
            [CLIP-L(eos_pad), CLIP-G(0_pad)] hidden state.

    Returns:
        Stacked tensor of shape [B, max_seq, D].
    """
    import torch

    if not pe_list:
        raise ValueError("pe_list must be non-empty")
    max_seq = max(int(t.shape[0]) for t in pe_list)
    if all(int(t.shape[0]) == max_seq for t in pe_list):
        return torch.stack(list(pe_list), dim=0)

    pad_vec = pad_token_embed
    if pad_vec.dim() == 1:
        pad_vec = pad_vec.unsqueeze(0)
    elif pad_vec.dim() == 3:
        pad_vec = pad_vec[0, -1:, :]
    elif pad_vec.dim() == 2 and pad_vec.shape[0] > 1:
        pad_vec = pad_vec[-1:, :]

    padded = []
    for t in pe_list:
        diff = max_seq - int(t.shape[0])
        if diff > 0:
            pad_block = pad_vec.to(device=t.device, dtype=t.dtype).expand(diff, -1)
            padded.append(torch.cat([t, pad_block], dim=0))
        else:
            padded.append(t)
    return torch.stack(padded, dim=0)


# ---------------------------------------------------------------------------
# 2. SNR-Scheduled Pseudo-Huber Loss & Input Perturbation (ip_noise_gamma)
# ---------------------------------------------------------------------------


def compute_huber_c_for_timesteps(
    huber_c: float,
    huber_schedule: str,
    alphas_cumprod: Optional[Any] = None,
    timesteps: Optional[Any] = None,
    device: Optional[Any] = None,
) -> Any:
    """Compute per-sample pseudo-Huber scale c for the given timesteps.

    Schedules:
      - "snr" (Kohya SNR-scaled): c = (huber_c / sqrt(1 + snr)).clamp(min=1e-4)
        which equals huber_c * sqrt(1 - alpha_bar_t). High-noise steps get larger c
        (robust to coarse outliers) while low-noise steps get smaller c (sharp skin/pore detail).
      - "exponential": c = huber_c * (t / T) clamped to >= 1e-4.
      - "constant": constant huber_c.
    """
    import torch

    base_c = max(1e-4, float(huber_c))
    sched = str(huber_schedule or "snr").strip().lower()

    if timesteps is None or alphas_cumprod is None or sched == "constant":
        return torch.tensor(base_c, dtype=torch.float32, device=device)

    t_long = timesteps.long()
    alpha_bar = alphas_cumprod.to(device=t_long.device, dtype=torch.float32)[t_long]
    if sched == "snr":
        snr = alpha_bar / (1.0 - alpha_bar).clamp(min=1e-8)
        c = base_c / torch.sqrt(1.0 + snr)
        return c.clamp(min=1e-4)
    if sched == "exponential":
        num_t = float(max(1, int(alphas_cumprod.shape[0])))
        frac = (t_long.float() / num_t).clamp(0.0, 1.0)
        return (base_c * frac).clamp(min=1e-4)
    return torch.full_like(alpha_bar, base_c)


def compute_pseudo_huber_loss(
    model_pred: Any,
    target: Any,
    huber_c: float = 0.1,
    huber_schedule: str = "snr",
    alphas_cumprod: Optional[Any] = None,
    timesteps: Optional[Any] = None,
) -> Any:
    """Compute Kohya pseudo-Huber loss sqrt((pred - target)^2 + c^2) - c in float32.

    Returns per-element loss tensor with the same shape as model_pred.
    """
    import torch

    diff = model_pred.float() - target.float()
    c = compute_huber_c_for_timesteps(
        huber_c=huber_c,
        huber_schedule=huber_schedule,
        alphas_cumprod=alphas_cumprod,
        timesteps=timesteps,
        device=diff.device,
    )
    if c.dim() == 1 and diff.dim() >= 2:
        view_shape = [c.shape[0]] + [1] * (diff.dim() - 1)
        c = c.view(*view_shape)
    return torch.sqrt(diff * diff + c * c) - c


def add_ip_noise_gamma(
    latents: Any,
    noise: Any,
    sqrt_alpha: Any,
    sqrt_one_minus_alpha: Any,
    ip_noise_gamma: float = 0.0,
    generator: Optional[Any] = None,
) -> Any:
    """Compute noisy latents with optional Input Perturbation noise (Ning et al. / Kohya).

    Target remains the clean noise while the UNet input receives perturbed noise:
    noisy_latents = sqrt_alpha * latents + sqrt_one_minus_alpha * (noise + gamma * eps).
    """
    import torch

    gamma = float(ip_noise_gamma or 0.0)
    if gamma > 0.0:
        if generator is not None:
            eps = torch.randn(
                noise.shape,
                device=noise.device,
                dtype=noise.dtype,
                generator=generator,
            )
        else:
            eps = torch.randn_like(noise)
        input_noise = noise + gamma * eps
    else:
        input_noise = noise
    return (sqrt_alpha * latents.float() + sqrt_one_minus_alpha * input_noise.float()).to(latents.dtype)


# ---------------------------------------------------------------------------
# 3. Automatic Face-Weighted Loss Masking (YuNet -> Haar -> Uniform Fallback)
# ---------------------------------------------------------------------------


def _find_face_model_path(filename: str, env_var: str = "") -> Optional[Path]:
    if env_var:
        env_p = os.environ.get(env_var, "").strip()
        if env_p:
            p = Path(env_p)
            if p.is_file() and p.stat().st_size > 10_000:
                return p
    ws_root = Path(os.environ.get("STUDIO_WORKSPACE_ROOT", "/workspace"))
    cand = ws_root / "models" / "face_detection" / filename
    if cand.is_file() and cand.stat().st_size > 10_000:
        return cand
    return None


def describe_face_detection_backend() -> dict[str, Any]:
    """Report whether OpenCV YuNet face-weighted loss and SFace best-epoch scoring are active or in fallback."""
    yunet_path = _find_face_model_path(YUNET_MODEL_FILENAME, "PLINTH_YUNET_MODEL_PATH")
    sface_path = _find_face_model_path(SFACE_MODEL_FILENAME, "PLINTH_SFACE_MODEL_PATH")
    try:
        import cv2  # type: ignore
    except Exception as exc:
        reason = f"cv2 not installed ({exc})"
        return {
            "face_mask_active": False,
            "sface_active": False,
            "face_mask_backend": "uniform_fallback",
            "sface_backend": "pil_fallback",
            "reason": reason,
            "summary": (
                f"Face-weighted loss & SFace best-epoch: FALLBACK ({reason}; "
                "face mask using uniform weights, best-epoch using PIL heuristic)"
            ),
        }

    has_yunet_api = hasattr(cv2, "FaceDetectorYN")
    has_sface_api = hasattr(cv2, "FaceRecognizerSF")
    yunet_ok = bool(yunet_path is not None and has_yunet_api)
    sface_ok = bool(yunet_ok and sface_path is not None and has_sface_api)

    reasons: list[str] = []
    if not has_yunet_api:
        reasons.append("cv2.FaceDetectorYN unavailable")
    elif yunet_path is None:
        reasons.append(f"{YUNET_MODEL_FILENAME} not found")
    if not has_sface_api:
        reasons.append("cv2.FaceRecognizerSF unavailable")
    elif sface_path is None:
        reasons.append(f"{SFACE_MODEL_FILENAME} not found")

    if yunet_ok and sface_ok:
        return {
            "face_mask_active": True,
            "sface_active": True,
            "face_mask_backend": "yunet_onnx",
            "sface_backend": "sface_onnx",
            "reason": "",
            "summary": "Face-weighted loss & SFace best-epoch: ACTIVE (cv2 + YuNet + SFace ONNX)",
        }

    face_backend = "yunet_onnx" if yunet_ok else "haar_or_uniform_fallback"
    sface_backend = "sface_onnx" if sface_ok else "pil_fallback"
    reason_str = "; ".join(reasons) or "optional ONNX model unavailable"
    return {
        "face_mask_active": yunet_ok,
        "sface_active": sface_ok,
        "face_mask_backend": face_backend,
        "sface_backend": sface_backend,
        "reason": reason_str,
        "summary": (
            f"Face-weighted loss ({face_backend}) & SFace best-epoch ({sface_backend}): "
            f"FALLBACK ({reason_str})"
        ),
    }


def detect_face_boxes_for_training(img: Image.Image) -> list[tuple[int, int, int, int]]:
    """Detect face bounding boxes (x1, y1, x2, y2) using OpenCV YuNet with Haar fallback.

    Returns [] cleanly when OpenCV is not installed or no face is detected.
    """
    try:
        import cv2
        import numpy as np
    except Exception:
        return []

    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    if w < 32 or h < 32:
        return []
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Primary: OpenCV YuNet ONNX (handles profiles, tilts, varied lighting)
    yunet_path = _find_face_model_path(YUNET_MODEL_FILENAME, "PLINTH_YUNET_MODEL_PATH")
    if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
        try:
            det = cv2.FaceDetectorYN.create(str(yunet_path), "", (w, h), 0.55, 0.3, 10)
            _, faces = det.detect(bgr)
            if faces is not None and len(faces) > 0:
                boxes: list[tuple[int, int, int, int]] = []
                for row in faces:
                    x, y, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    x1 = max(0, int(round(x)))
                    y1 = max(0, int(round(y)))
                    x2 = min(w, int(round(x + bw)))
                    y2 = min(h, int(round(y + bh)))
                    if x2 - x1 >= 12 and y2 - y1 >= 12:
                        boxes.append((x1, y1, x2, y2))
                if boxes:
                    return boxes
        except Exception:
            pass

    # Fallback: OpenCV Haar frontal cascade
    try:
        haar_xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if haar_xml.is_file():
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            cascade = cv2.CascadeClassifier(str(haar_xml))
            rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(32, 32))
            if rects is not None and len(rects) > 0:
                return [
                    (int(x), int(y), int(x + bw), int(y + bh))
                    for (x, y, bw, bh) in rects
                    if bw >= 12 and bh >= 12
                ]
    except Exception:
        pass

    return []


def _gaussian_blur_2d(tensor_4d: Any, sigma: float) -> Any:
    """Pure-PyTorch separable 2D Gaussian blur for [1, 1, H, W] masks."""
    import torch
    import torch.nn.functional as F

    if sigma <= 0.0:
        return tensor_4d
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=tensor_4d.device)
    kernel_1d = torch.exp(-0.5 * (coords / float(sigma)) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum().clamp(min=1e-8)

    kx = kernel_1d.view(1, 1, 1, -1)
    ky = kernel_1d.view(1, 1, -1, 1)
    out = F.pad(tensor_4d, (radius, radius, 0, 0), mode="replicate")
    out = F.conv2d(out, kx)
    out = F.pad(out, (0, 0, radius, radius), mode="replicate")
    out = F.conv2d(out, ky)
    return out


def build_face_loss_mask(
    latent_h: int,
    latent_w: int,
    face_boxes: Sequence[tuple[float, float, float, float]],
    img_w: int,
    img_h: int,
    face_weight: float = 2.25,
    feather_sigma: float = 2.0,
) -> Any:
    """Build a soft Gaussian-feathered face loss weight mask in latent space [1, H_lat, W_lat].

    - Face regions are weighted up to face_weight (~2.25x) vs 1.0 background.
    - Normalized per sample (mask / mask.mean()) so close-ups and full-body shots
      keep identical effective loss scale and LR stability.
    - Falls back to a uniform 1.0 weight map when no face is detected.
    """
    import torch

    lh = max(1, int(latent_h))
    lw = max(1, int(latent_w))
    fw = float(face_weight)

    if not face_boxes or fw <= 1.0 or img_w <= 0 or img_h <= 0:
        return torch.ones((1, lh, lw), dtype=torch.float32)

    ys = torch.arange(lh, dtype=torch.float32).view(lh, 1) + 0.5
    xs = torch.arange(lw, dtype=torch.float32).view(1, lw) + 0.5
    mask = torch.zeros((lh, lw), dtype=torch.float32)

    sx = float(lw) / float(img_w)
    sy = float(lh) / float(img_h)
    has_any = False

    for box in face_boxes:
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if x2 <= x1 or y2 <= y1:
            continue
        cx = 0.5 * (x1 + x2) * sx
        cy = 0.5 * (y1 + y2) * sy
        # Slight 10% margin around detected face for forehead/chin/jawline
        rx = max(1.0, 0.55 * (x2 - x1) * sx)
        ry = max(1.0, 0.55 * (y2 - y1) * sy)
        ellipse = (((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2) <= 1.0
        if ellipse.any():
            mask = torch.maximum(mask, ellipse.float())
            has_any = True

    if not has_any:
        return torch.ones((1, lh, lw), dtype=torch.float32)

    mask_4d = mask.view(1, 1, lh, lw)
    if feather_sigma > 0.0:
        mask_4d = _gaussian_blur_2d(mask_4d, sigma=float(feather_sigma))
        peak = float(mask_4d.max().item())
        if peak > 1e-6:
            mask_4d = mask_4d / peak

    weight_map = 1.0 + (fw - 1.0) * mask_4d
    mean_val = weight_map.mean().clamp(min=1e-6)
    weight_map = weight_map / mean_val
    return weight_map.squeeze(0).contiguous()


# ---------------------------------------------------------------------------
# 4. LoRA Weight EMA (Step Warmup, Non-Mutating Export, Clean Resume State)
# ---------------------------------------------------------------------------


class LoRAWeightEMA:
    """Exponential Moving Average over trainable LoRA weights.

    - Warmup decay: min(decay, (1 + step) / (10 + step)).
    - Only updates parameters with requires_grad=True so frozen/offloaded TEs stay intact.
    - export_weight() returns EMA shadow tensors without mutating raw optimizer weights.
    """

    def __init__(self, named_params: dict[str, Any], decay: float = 0.995) -> None:
        self.decay = max(0.0, min(0.99999, float(decay)))
        self.step = 0
        self.shadow: dict[str, Any] = {
            name: param.detach().float().clone()
            for name, param in named_params.items()
        }

    def effective_decay(self) -> float:
        warmup = (1.0 + float(self.step)) / (10.0 + float(self.step))
        return min(self.decay, warmup)

    def update(self, named_params: dict[str, Any]) -> None:
        self.step += 1
        d = self.effective_decay()
        one_minus_d = 1.0 - d
        for name, param in named_params.items():
            if not getattr(param, "requires_grad", True):
                continue
            p_data = param.detach().float()
            shadow = self.shadow.get(name)
            if shadow is None:
                self.shadow[name] = p_data.clone()
                continue
            if shadow.device != p_data.device:
                shadow = shadow.to(device=p_data.device)
                self.shadow[name] = shadow
            shadow.mul_(d).add_(p_data, alpha=one_minus_d)

    def export_weight(self, name: str, fallback: Any) -> Any:
        shadow = self.shadow.get(name)
        return shadow if shadow is not None else fallback

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "step": self.step,
            "shadow": {k: v.detach().cpu().clone() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any], device: Optional[Any] = None) -> None:
        if not isinstance(state, dict):
            return
        if "decay" in state:
            self.decay = max(0.0, min(0.99999, float(state["decay"])))
        if "step" in state:
            self.step = max(0, int(state["step"]))
        saved_shadow = state.get("shadow")
        if isinstance(saved_shadow, dict):
            for k, v in saved_shadow.items():
                if k in self.shadow:
                    target_dev = device if device is not None else self.shadow[k].device
                    self.shadow[k] = v.detach().float().to(device=target_dev).clone()
                else:
                    target_dev = device if device is not None else v.device
                    self.shadow[k] = v.detach().float().to(device=target_dev).clone()


# ---------------------------------------------------------------------------
# 5. Auto Best-Epoch Face Similarity Scorer (SFace ONNX + Pure-PIL Fallback)
# ---------------------------------------------------------------------------


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        na += fa * fa
        nb += fb * fb
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / denom))


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]


def _pil_portrait_embedding(img: Image.Image, crop_box: Optional[tuple[int, int, int, int]] = None) -> list[float]:
    """Lightweight dependency-free fallback face embedding using normalized RGB + gradient grid."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if crop_box is not None:
        x1, y1, x2, y2 = crop_box
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(x1 + 1, min(w, int(x2)))
        y2 = max(y1 + 1, min(h, int(y2)))
        crop = rgb.crop((x1, y1, x2, y2))
    else:
        crop = rgb.crop((int(w * 0.2), int(h * 0.1), max(1, int(w * 0.8)), max(1, int(h * 0.75))))

    small = crop.resize((16, 16), Image.Resampling.BILINEAR)
    pixels = list(small.get_flattened_data()) if hasattr(small, "get_flattened_data") else list(small.getdata())
    r_vals = [p[0] / 255.0 for p in pixels]
    g_vals = [p[1] / 255.0 for p in pixels]
    b_vals = [p[2] / 255.0 for p in pixels]
    lum = [0.299 * r + 0.587 * g + 0.114 * b for r, g, b in zip(r_vals, g_vals, b_vals)]

    mean_l = sum(lum) / max(1, len(lum))
    feats: list[float] = []
    for r, g, b, l in zip(r_vals, g_vals, b_vals, lum):
        feats.append(r - mean_l)
        feats.append(g - mean_l)
        feats.append(b - mean_l)
    for y in range(16):
        row_off = y * 16
        for x in range(15):
            feats.append(lum[row_off + x + 1] - lum[row_off + x])
    for y in range(15):
        row_off = y * 16
        for x in range(16):
            feats.append(lum[row_off + 16 + x] - lum[row_off + x])
    return _l2_normalize(feats)


class FaceSimilarityScorer:
    """Scores per-epoch preview images against dataset portrait faces.

    Uses OpenCV YuNet + SFace ONNX (cv2.FaceRecognizerSF) when available, and falls back
    cleanly to a lightweight pure-PIL portrait embedding scorer when offline or on CPU-only
    environments without OpenCV.
    """

    def __init__(self) -> None:
        self.backend = "pil_fallback"
        self._yunet_path = _find_face_model_path(YUNET_MODEL_FILENAME, "PLINTH_YUNET_MODEL_PATH")
        self._sface_path = _find_face_model_path(SFACE_MODEL_FILENAME, "PLINTH_SFACE_MODEL_PATH")
        self._recognizer: Any = None
        self._ref_centroid: Optional[list[float]] = None

        if self._yunet_path is not None and self._sface_path is not None:
            try:
                import cv2

                if hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF"):
                    self._recognizer = cv2.FaceRecognizerSF.create(str(self._sface_path), "")
                    self.backend = "sface_onnx"
            except Exception:
                self._recognizer = None
                self.backend = "pil_fallback"

    def extract_embedding(self, img: Image.Image) -> Optional[list[float]]:
        if self.backend == "sface_onnx" and self._recognizer is not None and self._yunet_path is not None:
            try:
                import cv2
                import numpy as np

                rgb = np.asarray(img.convert("RGB"))
                h, w = rgb.shape[:2]
                if w >= 32 and h >= 32:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    det = cv2.FaceDetectorYN.create(str(self._yunet_path), "", (w, h), 0.55, 0.3, 5)
                    _, faces = det.detect(bgr)
                    if faces is not None and len(faces) > 0:
                        best_face = max(faces, key=lambda r: float(r[2]) * float(r[3]))
                        aligned = self._recognizer.alignCrop(bgr, best_face)
                        feat = self._recognizer.feature(aligned)
                        return _l2_normalize(feat.flatten().tolist())
            except Exception:
                pass

        boxes = detect_face_boxes_for_training(img)
        best_box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) if boxes else None
        return _pil_portrait_embedding(img, crop_box=best_box)

    def fit_reference_images(self, images: Sequence[Image.Image]) -> int:
        embs: list[list[float]] = []
        for im in images:
            try:
                e = self.extract_embedding(im)
                if e and any(abs(x) > 1e-8 for x in e):
                    embs.append(e)
            except Exception:
                continue
        if not embs:
            self._ref_centroid = None
            return 0
        dim = len(embs[0])
        centroid = [0.0] * dim
        for e in embs:
            if len(e) != dim:
                continue
            for i, val in enumerate(e):
                centroid[i] += val
        self._ref_centroid = _l2_normalize(centroid)
        return len(embs)

    def score_previews(self, previews: Sequence[Image.Image]) -> Optional[float]:
        if not self._ref_centroid or not previews:
            return None
        scores: list[float] = []
        for im in previews:
            try:
                e = self.extract_embedding(im)
                if e and len(e) == len(self._ref_centroid):
                    sim = cosine_similarity(e, self._ref_centroid)
                    scores.append(max(0.0, min(1.0, sim)))
            except Exception:
                continue
        if not scores:
            return None
        return round(sum(scores) / len(scores), 4)


def select_recommended_best_epoch(epoch_scores: dict[int, float]) -> Optional[int]:
    """Select the epoch with highest face similarity (ties favor earlier epoch to avoid overcooking)."""
    if not epoch_scores:
        return None
    best_ep: Optional[int] = None
    best_score = -1.0
    for ep in sorted(epoch_scores.keys()):
        sc = float(epoch_scores[ep])
        if sc > best_score + 1e-9:
            best_score = sc
            best_ep = int(ep)
    return best_ep


# ---------------------------------------------------------------------------
# 6. Full Kohya ss_* & SAI modelspec.* Safetensors Metadata
# ---------------------------------------------------------------------------


def build_tag_frequency(captions: Sequence[str], repeats: int, dataset_key: str) -> dict[str, dict[str, int]]:
    """Build Kohya-compatible ss_tag_frequency mapping {subset_name: {tag: count}}."""
    counts: Counter[str] = Counter()
    rep = max(1, int(repeats))
    for cap in captions:
        for raw_tag in str(cap or "").split(","):
            tag = raw_tag.strip()
            if tag:
                counts[tag] += rep
    return {dataset_key: dict(counts.most_common())}


def build_lora_safetensors_metadata(
    *,
    slug: str,
    network_dim: int,
    network_alpha: int,
    unet_lr: float,
    text_encoder_lr: float,
    min_snr_gamma: float,
    huber_schedule: str,
    huber_c: float,
    ip_noise_gamma: float,
    captions: Sequence[str],
    repeats: int,
    target_w: int,
    target_h: int,
    enable_bucket: bool,
    bucket_no_upscale: bool,
    clip_skip: int,
    epoch_num: int,
    num_epochs: int,
    step_num: int,
    lr_scheduler: str,
    optimizer_name: str,
    noise_offset: float,
    flip_aug: bool,
    network_dropout: float,
    base_model_name: str,
    prediction_type: str = "epsilon",
    dataset_sha: str = "",
    training_goal: str = "person",
    ema_decay: float = 0.0,
    face_loss_weight: float = 1.0,
    loss_type: str = "huber",
) -> dict[str, str]:
    """Build complete Kohya ss_* and SAI modelspec.* safetensors metadata.

    Every key and value is strictly str as required by safetensors.
    """
    subset_key = f"{max(1, int(repeats))}_{slug}"
    tag_freq = build_tag_frequency(captions, repeats=repeats, dataset_key=subset_key)
    pred_spec = "v" if str(prediction_type).strip().lower() == "v_prediction" else "epsilon"
    now_iso = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()

    raw_meta: dict[str, Any] = {
        # Kohya ss_* standard metadata
        "ss_network_module": "networks.lora",
        "ss_network_dim": str(int(network_dim)),
        "ss_network_alpha": str(int(network_alpha)),
        "ss_network_dropout": str(float(network_dropout)),
        "ss_unet_lr": str(float(unet_lr)),
        "ss_text_encoder_lr": str(float(text_encoder_lr)),
        "ss_learning_rate": str(float(unet_lr)),
        "ss_min_snr_gamma": str(float(min_snr_gamma)),
        "ss_loss_type": str(loss_type),
        "ss_huber_schedule": str(huber_schedule),
        "ss_huber_c": str(float(huber_c)),
        "ss_ip_noise_gamma": str(float(ip_noise_gamma)),
        "ss_tag_frequency": json.dumps(tag_freq, ensure_ascii=False),
        "ss_resolution": f"({int(target_w)}, {int(target_h)})",
        "ss_enable_bucket": "True" if enable_bucket else "False",
        "ss_bucket_no_upscale": "True" if bucket_no_upscale else "False",
        "ss_clip_skip": str(int(clip_skip)),
        "ss_epoch": str(int(epoch_num)),
        "ss_num_epochs": str(int(num_epochs)),
        "ss_steps": str(int(step_num)),
        "ss_lr_scheduler": str(lr_scheduler),
        "ss_optimizer": str(optimizer_name),
        "ss_noise_offset": str(float(noise_offset)),
        "ss_flip_aug": "True" if flip_aug else "False",
        "ss_sd_model_name": str(base_model_name or ""),
        "ss_base_model_version": "sdxl_base_v1-0",
        # SAI ModelSpec 1.0.0 metadata (Forge / ComfyUI / Civitai)
        "modelspec.sai_model_spec": "1.0.0",
        "modelspec.architecture": "stable-diffusion-xl-v1-base/lora",
        "modelspec.implementation": "diffusers",
        "modelspec.title": str(slug),
        "modelspec.resolution": f"{int(target_w)}x{int(target_h)}",
        "modelspec.prediction_type": pred_spec,
        "modelspec.date": now_iso,
        # Plinth Native provenance metadata
        "plinth_engine": "native",
        "plinth_dataset_sha256": str(dataset_sha or ""),
        "plinth_training_goal": str(training_goal or "person"),
        "plinth_ema_decay": str(float(ema_decay)),
        "plinth_face_loss_weight": str(float(face_loss_weight)),
    }
    return {str(k): str(v) for k, v in raw_meta.items()}


# ---------------------------------------------------------------------------
# Hybrid Preference Training (Diffusion-DPO + SFT Anchor, Zero-VRAM Ref,
# Pure-Python Kohya .safetensors Loader, Manifest-Keyed Latent Cache, Replay)
# ---------------------------------------------------------------------------

def compute_latent_cache_key(
    *,
    dataset_sha: str,
    vae_fp: str,
    target_w: int,
    target_h: int,
    enable_bucket: bool,
    bucket_no_upscale: bool,
    max_bucket_area: int,
    enable_face_loss_mask: bool,
    face_loss_weight: float,
    pref_manifest_hash: str = "",
    exp_round: Optional[int] = None,
) -> str:
    """Compute the latents_v3 cache key, including preference manifest hash and experimental round when present."""
    import hashlib

    raw = (
        f"latents_v3|{dataset_sha}|{vae_fp}|{target_w}x{target_h}"
        f"|b={int(enable_bucket)}|bnu={int(bucket_no_upscale)}|mba={max_bucket_area}"
        f"|flm={int(enable_face_loss_mask)}|flw={face_loss_weight:.2f}"
    )
    if pref_manifest_hash:
        raw += f"|pm={pref_manifest_hash}"
    if exp_round is not None:
        raw += f"|xr={int(exp_round)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def compute_diffusion_dpo_loss(
    e_policy_w: Any,
    e_ref_w: Any,
    e_policy_l: Any,
    e_ref_l: Any,
    *,
    beta: float = 25.0,
    sft_anchor_weight: float = 0.5,
    diff_clamp: float = 2.0,
) -> tuple[Any, Any, Any, Any]:
    """Compute Diffusion-DPO + SFT Anchor loss.

    delta_w = E_policy(x_w) - E_ref(x_w)
    delta_l = E_policy(x_l) - E_ref(x_l)
    diff = clamp(delta_w - delta_l, -diff_clamp, diff_clamp)
    L_dpo = -F.logsigmoid(-beta * diff)
    L_total = L_dpo + sft_anchor_weight * E_policy(x_w)
    """
    import torch
    import torch.nn.functional as F

    delta_w = e_policy_w.float() - e_ref_w.float().detach()
    delta_l = e_policy_l.float() - e_ref_l.float().detach()
    diff = torch.clamp(delta_w - delta_l, -float(diff_clamp), float(diff_clamp))
    l_dpo = -F.logsigmoid(-float(beta) * diff)
    l_total = l_dpo + float(sft_anchor_weight) * e_policy_w.float()
    return l_total, l_dpo, delta_w, delta_l


class ZeroVramDpoReference:
    """Context manager for zero-VRAM Diffusion-DPO reference forward passes.

    - Mode (a) New LoRA (snapshot=None): sets scale=0.0 on all lora_modules, then restores.
    - Mode (b) Continue LoRA (snapshot={kohya_name: (down_bf16, up_bf16)}): temporarily swaps
      lora_down/lora_up weights to the frozen starting snapshot, then restores live weights.
    """

    def __init__(
        self,
        lora_modules: Sequence[Any],
        snapshot: Optional[dict[str, tuple[Any, Any]]] = None,
    ) -> None:
        self.lora_modules = list(lora_modules)
        self.snapshot = snapshot
        self._saved_scales: list[float] = []
        self._saved_weights: list[tuple[Any, Any, Any]] = []

    def __enter__(self) -> "ZeroVramDpoReference":
        import torch

        if self.snapshot is None:
            self._saved_scales = [float(m.scale) for m in self.lora_modules]
            for m in self.lora_modules:
                m.scale = 0.0
        else:
            self._saved_weights = []
            with torch.no_grad():
                for m in self.lora_modules:
                    kname = getattr(m, "kohya_name", "")
                    if kname in self.snapshot:
                        snap_down, snap_up = self.snapshot[kname]
                        orig_down = m.lora_down.weight.data.clone()
                        orig_up = m.lora_up.weight.data.clone()
                        self._saved_weights.append((m, orig_down, orig_up))
                        m.lora_down.weight.data.copy_(
                            snap_down.to(device=m.lora_down.weight.device, dtype=m.lora_down.weight.dtype)
                        )
                        m.lora_up.weight.data.copy_(
                            snap_up.to(device=m.lora_up.weight.device, dtype=m.lora_up.weight.dtype)
                        )
                    else:
                        self._saved_weights.append((m, None, float(m.scale)))
                        m.scale = 0.0
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        import torch

        if self.snapshot is None:
            for m, sc in zip(self.lora_modules, self._saved_scales):
                m.scale = sc
        else:
            with torch.no_grad():
                for m, orig_down, orig_up in self._saved_weights:
                    if orig_down is None:
                        m.scale = float(orig_up)
                    else:
                        m.lora_down.weight.data.copy_(orig_down)
                        m.lora_up.weight.data.copy_(orig_up)
        self._saved_scales = []
        self._saved_weights = []


def load_kohya_lora_safetensors(path: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """Load tensors and metadata from a .safetensors file with zero hard dependency on safetensors pkg."""
    import struct
    import torch

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"LoRA safetensors not found: {p}")

    dtype_map = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }

    with p.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) < 8:
            raise ValueError(f"Invalid safetensors file (too short): {p}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_offset = 8 + hdr_len
        metadata = dict(header.get("__metadata__") or {})
        tensors: dict[str, Any] = {}
        for k, meta in header.items():
            if k == "__metadata__" or not isinstance(meta, dict):
                continue
            dt = dtype_map.get(str(meta.get("dtype", "")))
            if dt is None:
                continue
            start, end = meta["data_offsets"]
            shape = tuple(int(d) for d in meta["shape"])
            f.seek(data_offset + int(start))
            buf = bytearray(f.read(int(end) - int(start)))
            if len(buf) == 0:
                t = torch.empty(shape, dtype=dt)
            else:
                t = torch.frombuffer(buf, dtype=dt).clone().reshape(shape)
            tensors[k] = t
    # Accept both canonical (lora_te1_text_model_...) and flattened transformers-5
    # (lora_te1_encoder_...) CLIP-L spellings; expose canonical keys to callers.
    # When flattened keys are present, also write a canonical-key copy next to the
    # original (the original is never modified) for continue / resume consumers.
    from app.services.lora_key_compat import canonical_lora_path_for_load, canonicalize_lora_state

    canonical_lora_path_for_load(p)

    return canonicalize_lora_state(tensors), metadata


def save_kohya_lora_safetensors(
    path: Path,
    tensors: dict[str, Any],
    metadata: Optional[dict[str, str]] = None,
) -> None:
    """Save tensors + metadata to .safetensors atomically (works with or without safetensors pkg)."""
    import struct
    import uuid
    import torch

    rev_dtype = {
        torch.float32: "F32",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.float64: "F64",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.int16: "I16",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.bool: "BOOL",
    }

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().cpu().contiguous()
        dt_str = rev_dtype.get(t.dtype)
        if dt_str is None:
            t = t.to(torch.float32).contiguous()
            dt_str = "F32"
        # raw bytes via uint8 view
        raw = bytes(t.reshape(-1).view(torch.uint8).tolist()) if t.numel() > 0 else b""
        nbytes = len(raw)
        header[k] = {
            "dtype": dt_str,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        chunks.append(raw)
        offset += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp = p.with_suffix(f".safetensors.tmp.{uuid.uuid4().hex[:8]}")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)
    os.replace(tmp, p)


def infer_lora_dim_alpha_from_state(state: dict[str, Any]) -> tuple[Optional[int], Optional[int]]:
    """Infer (network_dim, network_alpha) from a Kohya LoRA state dict."""
    dim: Optional[int] = None
    alpha: Optional[int] = None
    for k, t in state.items():
        if k.endswith(".lora_down.weight") and hasattr(t, "shape") and len(t.shape) >= 2:
            dim = int(t.shape[0])
            alpha_key = k[: -len(".lora_down.weight")] + ".alpha"
            if alpha_key in state:
                try:
                    alpha = int(round(float(state[alpha_key].item())))
                except Exception:
                    pass
            break
    if dim is not None and alpha is None:
        alpha = dim
    return dim, alpha


def load_starting_lora_into_modules(
    lora_modules: Sequence[Any],
    state: dict[str, Any],
) -> tuple[int, dict[str, tuple[Any, Any]]]:
    """Load Kohya-key LoRA weights into lora_modules (fp32) and return a frozen bf16 DPO ref snapshot."""
    import torch

    from app.services.lora_key_compat import canonical_lora_key, canonicalize_lora_state

    # Normalize both spellings of CLIP-L keys (canonical text_model-wrapped and
    # flattened transformers-5) before matching against module names.
    state = canonicalize_lora_state(state)
    loaded = 0
    snapshot: dict[str, tuple[Any, Any]] = {}
    with torch.no_grad():
        for m in lora_modules:
            kname = getattr(m, "kohya_name", "")
            ekey = getattr(m, "export_key", "") or kname
            matched_prefix = ""
            cands: list[str] = []
            for cand in (ekey, kname):
                if cand:
                    for c in (cand, canonical_lora_key(cand)):
                        if c not in cands:
                            cands.append(c)
            for cand in cands:
                if f"{cand}.lora_down.weight" in state and f"{cand}.lora_up.weight" in state:
                    matched_prefix = cand
                    break
            if not matched_prefix:
                continue
            dk = f"{matched_prefix}.lora_down.weight"
            uk = f"{matched_prefix}.lora_up.weight"
            ak = f"{matched_prefix}.alpha"
            dw = state[dk]
            uw = state[uk]
            if tuple(dw.shape) != tuple(m.lora_down.weight.shape) or tuple(uw.shape) != tuple(m.lora_up.weight.shape):
                continue
            m.lora_down.weight.data.copy_(dw.to(device=m.lora_down.weight.device, dtype=torch.float32))
            m.lora_up.weight.data.copy_(uw.to(device=m.lora_up.weight.device, dtype=torch.float32))
            if ak in state:
                try:
                    a_val = float(state[ak].item())
                    m.alpha = a_val
                    m.scale = a_val / float(m.rank)
                except Exception:
                    pass
            snapshot[kname] = (
                m.lora_down.weight.data.detach().to(dtype=torch.bfloat16).clone(),
                m.lora_up.weight.data.detach().to(dtype=torch.bfloat16).clone(),
            )
            loaded += 1
    return loaded, snapshot


def mix_replay_schedule(
    pref_items: Sequence[Any],
    replay_items: Sequence[Any],
    *,
    replay_ratio: float = 0.35,
    seed: int = 42,
) -> list[Any]:
    """Mix ~replay_ratio fraction of original-project replay items into a preference epoch schedule."""
    import random

    pref = list(pref_items)
    rep = list(replay_items)
    r = max(0.0, min(0.8, float(replay_ratio)))
    if not pref or not rep or r <= 0.0:
        return pref
    n_replay = max(1, int(round(len(pref) * r / max(1e-6, 1.0 - r))))
    rng = random.Random(int(seed))
    chosen_replay = [rep[rng.randrange(len(rep))] for _ in range(n_replay)]
    combined = pref + chosen_replay
    rng.shuffle(combined)
    return combined
