"""Plinth Native SDXL/Pony LoRA Training Worker (L40S-optimized PyTorch + diffusers).

Spawned as a subprocess in the GPU Python environment (never bloats Plinth's web venv).
Emits structured single-line JSON telemetry prefixed with 'PLINTH_EVENT:' on stdout.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

# Ensure Plinth native_extras is importable without touching Kohya's pinned packages
_EXTRAS = os.environ.get("PLINTH_NATIVE_EXTRAS", "/workspace/plinth/native_extras")
if _EXTRAS and os.path.isdir(_EXTRAS) and _EXTRAS not in sys.path:
    sys.path.insert(0, _EXTRAS)

from PIL import Image, ImageOps


def emit_event(payload: dict[str, Any]) -> None:
    """Emit a single-line structured JSON event for native_trainer.py."""
    print("PLINTH_EVENT:" + json.dumps(payload, ensure_ascii=False), flush=True)


def log_line(msg: str) -> None:
    print(f"[Plinth Native] {msg}", flush=True)


def snap_to_64(value: int, min_val: int = 256, max_val: int = 2048) -> int:
    clamped = max(min_val, min(max_val, int(value)))
    snapped = int(round(clamped / 64.0) * 64)
    return max(min_val, min(max_val, snapped))


def compute_bucket_size(
    img_w: int,
    img_h: int,
    target_w: int,
    target_h: int,
    enable_bucket: bool,
) -> tuple[int, int]:
    """Compute snap_to_64 bucket dimensions preserving aspect ratio when bucketing is enabled."""
    if not enable_bucket or img_w <= 0 or img_h <= 0:
        return snap_to_64(target_w), snap_to_64(target_h)
    target_area = float(snap_to_64(target_w) * snap_to_64(target_h))
    aspect = float(img_w) / float(img_h)
    bw = snap_to_64(int(round(math.sqrt(target_area * aspect))))
    bh = snap_to_64(int(round(math.sqrt(target_area / aspect))))
    return bw, bh


def augment_caption(
    caption: str,
    keep_tokens: int = 1,
    shuffle_tags: bool = False,
    tag_dropout_rate: float = 0.0,
    caption_dropout_rate: float = 0.0,
    rng: Optional[random.Random] = None,
) -> str:
    """Apply keep_tokens-safe tag shuffling, per-tag dropout, and full caption dropout."""
    r = rng or random
    text = (caption or "").strip()
    if not text:
        return ""
    if caption_dropout_rate > 0.0 and r.random() < caption_dropout_rate:
        return ""
    if not shuffle_tags and tag_dropout_rate <= 0.0:
        return text

    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) <= max(1, keep_tokens):
        return text

    kt = max(0, min(keep_tokens, len(parts)))
    head = parts[:kt]
    tail = parts[kt:]

    if tag_dropout_rate > 0.0 and tail:
        kept_tail = [t for t in tail if r.random() >= tag_dropout_rate]
        tail = kept_tail if kept_tail else tail[:1]

    if shuffle_tags and len(tail) > 1:
        r.shuffle(tail)

    return ", ".join(head + tail)


def _file_fingerprint(path: str) -> str:
    if not path:
        return "none"
    p = Path(path)
    if not p.is_file():
        return p.name
    st = p.stat()
    return f"{p.name}:{st.st_size}:{int(st.st_mtime)}"


def _save_safetensors_atomic(
    tensors: dict[str, Any],
    metadata: dict[str, str],
    dest_path: Path,
) -> None:
    from safetensors.torch import save_file

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f".{dest_path.name}.part")
    save_file(tensors, str(part_path), metadata=metadata)
    part_path.replace(dest_path)


def run_training(cfg: dict[str, Any]) -> int:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline
    from diffusers.models.attention_processor import AttnProcessor2_0

    # ------------------------------------------------------------------
    # Graceful Stop Early signal + stop-flag handling
    # ------------------------------------------------------------------
    stop_requested = {"flag": False}
    stop_flag_path = Path(cfg["stop_flag_path"]) if cfg.get("stop_flag_path") else None

    def _on_stop_signal(signum: int, _frame: Any) -> None:
        stop_requested["flag"] = True

    signal.signal(signal.SIGUSR1, _on_stop_signal)
    signal.signal(signal.SIGTERM, _on_stop_signal)

    def should_stop() -> bool:
        if stop_requested["flag"]:
            return True
        if stop_flag_path and stop_flag_path.exists():
            stop_requested["flag"] = True
            return True
        return False

    # ------------------------------------------------------------------
    # 1. CUDA & L40S Speed Configuration
    # ------------------------------------------------------------------
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Plinth Native training.")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    props = torch.cuda.get_device_properties(0)
    vram_total_gb = props.total_memory / (1024 ** 3)
    gpu_name = props.name
    log_line(f"GPU: {gpu_name} ({vram_total_gb:.1f} GB VRAM) · TF32 + cuDNN benchmark + Fused SDPA enabled")

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Gradient checkpointing policy:
    # Auto-OFF on >= 32 GB GPUs (e.g. L40S 48 GB) for ~30% faster step speed!
    gc_mode = str(cfg.get("gradient_checkpointing", "auto")).lower()
    train_te = float(cfg.get("text_encoder_lr", 0.0)) > 0.0
    if gc_mode == "on":
        use_grad_ckpt = True
    elif gc_mode == "off":
        use_grad_ckpt = False
    else:
        use_grad_ckpt = vram_total_gb < 32.0

    log_line(
        f"Gradient checkpointing: {'ON' if use_grad_ckpt else 'OFF (fast mode for >=32GB GPU)'} "
        f"(mode={gc_mode}, train_te={train_te})"
    )

    # ------------------------------------------------------------------
    # 2. Discover Dataset Images & Captions
    # ------------------------------------------------------------------
    subset_dir = Path(cfg["subset_dir"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = str(cfg["slug"])
    model_family = str(cfg.get("model_family", "pony")).lower()
    clip_skip = 2 if model_family in ("pony", "illustrious") else 1

    target_w = int(cfg.get("resolution_width", 832))
    target_h = int(cfg.get("resolution_height", 1152))
    enable_bucket = bool(cfg.get("enable_bucket", True))
    repeats = max(1, int(cfg.get("repeats", 10)))
    epochs = max(1, int(cfg.get("epochs", 10)))
    batch_size = max(1, int(cfg.get("batch_size", 2)))
    save_every = max(1, int(cfg.get("save_every_n_epochs", 1)))
    keep_tokens = int(cfg.get("keep_tokens", 1))
    shuffle_tags = bool(cfg.get("shuffle_tags", True))
    tag_dropout_rate = float(cfg.get("tag_dropout_rate", 0.0))
    caption_dropout_rate = float(cfg.get("caption_dropout_rate", 0.05))
    min_snr_gamma = float(cfg.get("min_snr_gamma", 5.0))
    noise_offset = float(cfg.get("noise_offset", 0.0))
    loss_type = str(cfg.get("loss_type", "mse")).lower()
    network_dim = int(cfg.get("network_dim", 32))
    network_alpha = int(cfg.get("network_alpha", 16))
    use_locon = bool(cfg.get("use_locon", False))
    conv_dim = int(cfg.get("conv_dim", 16))
    conv_alpha = int(cfg.get("conv_alpha", 8))
    unet_lr = float(cfg.get("unet_lr", 1e-4))
    te_lr = float(cfg.get("text_encoder_lr", 0.0))
    lr_scheduler_name = str(cfg.get("lr_scheduler", "cosine")).lower()
    warmup_pct = float(cfg.get("lr_warmup_percent", 5.0))

    allowed_ext = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    raw_items: list[dict[str, Any]] = []
    hash_acc = hashlib.sha256()

    for img_path in sorted(subset_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in allowed_ext:
            continue
        txt_path = subset_dir / f"{img_path.stem}.txt"
        caption = ""
        if txt_path.is_file():
            caption = txt_path.read_text(encoding="utf-8", errors="replace").strip()
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            orig_w, orig_h = im.size
        bw, bh = compute_bucket_size(orig_w, orig_h, target_w, target_h, enable_bucket)
        st = img_path.stat()
        hash_acc.update(f"{img_path.name}:{st.st_size}:{int(st.st_mtime)}:{bw}x{bh}:{caption}\n".encode("utf-8"))
        raw_items.append(
            {
                "filename": img_path.name,
                "path": str(img_path),
                "orig_w": orig_w,
                "orig_h": orig_h,
                "bucket_w": bw,
                "bucket_h": bh,
                "caption": caption,
            }
        )

    if not raw_items:
        raise RuntimeError(f"No training images found in {subset_dir}")

    dataset_sha = str(cfg.get("dataset_sha256") or "") or hash_acc.hexdigest()
    log_line(f"Dataset: {len(raw_items)} images × {repeats} repeats · batch_size={batch_size} · epochs={epochs}")

    # ------------------------------------------------------------------
    # 3. Load SDXL / Pony Single-File Checkpoint
    # ------------------------------------------------------------------
    ckpt_path = str(cfg["base_model_path"])
    vae_path = str(cfg.get("vae_path") or "")
    emit_event({"event": "cache", "phase": "loading_model", "done": 0, "total": 1, "cache_hit": False})
    log_line(f"Loading checkpoint: {Path(ckpt_path).name}")

    pipe = StableDiffusionXLPipeline.from_single_file(
        ckpt_path,
        torch_dtype=torch.bfloat16,
        use_safetensors=ckpt_path.lower().endswith(".safetensors"),
    )

    if vae_path and Path(vae_path).is_file():
        log_line(f"Loading external VAE: {Path(vae_path).name}")
        pipe.vae = AutoencoderKL.from_single_file(vae_path, torch_dtype=torch.float32)

    unet = pipe.unet
    vae = pipe.vae
    text_encoder = pipe.text_encoder
    text_encoder_2 = pipe.text_encoder_2
    tokenizer = pipe.tokenizer
    tokenizer_2 = pipe.tokenizer_2
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    del pipe
    gc.collect()

    # Determine prediction type (epsilon vs v_prediction)
    pred_type = str(cfg.get("prediction_type") or noise_scheduler.config.prediction_type or "epsilon")
    noise_scheduler.config.prediction_type = pred_type
    log_line(f"Prediction type: {pred_type} · CLIP skip: {clip_skip}")

    # ------------------------------------------------------------------
    # 4. Dataset-Hash Disk + GPU-Resident Latent & TE Pre-Caching
    # ------------------------------------------------------------------
    cache_root = Path(cfg.get("train_cache_dir") or "/workspace/plinth/train_cache")
    cache_root.mkdir(parents=True, exist_ok=True)

    vae_fp = _file_fingerprint(vae_path) if vae_path else _file_fingerprint(ckpt_path)
    latent_key = hashlib.sha256(
        f"latents_v1|{dataset_sha}|{vae_fp}|{target_w}x{target_h}|b={int(enable_bucket)}".encode("utf-8")
    ).hexdigest()[:20]
    latent_cache_path = cache_root / f"latents_{latent_key}.pt"

    latents_data: list[dict[str, Any]] = []
    if latent_cache_path.is_file():
        log_line(f"Latent cache HIT ({latent_cache_path.name}) — skipping VAE encoding!")
        emit_event({"event": "cache", "phase": "latents", "done": len(raw_items), "total": len(raw_items), "cache_hit": True})
        latents_data = torch.load(latent_cache_path, map_location="cpu", weights_only=False)
    else:
        log_line(f"Encoding {len(raw_items)} images into VAE latents (fp32 encode -> bf16 cache)...")
        vae.to(device=device, dtype=torch.float32)
        vae.eval()
        vae.requires_grad_(False)
        scaling_factor = float(getattr(vae.config, "scaling_factor", 0.13025))

        # Group by bucket for fast batched VAE encoding
        by_bucket: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, item in enumerate(raw_items):
            by_bucket[(item["bucket_w"], item["bucket_h"])].append(idx)

        latents_by_idx: dict[int, dict[str, Any]] = {}
        done = 0
        vae_bs = 4 if vram_total_gb >= 24.0 else 2

        import numpy as np

        with torch.inference_mode():
            for (bw, bh), idxs in by_bucket.items():
                for start in range(0, len(idxs), vae_bs):
                    chunk = idxs[start : start + vae_bs]
                    batch_tensors = []
                    meta_chunk = []
                    for idx in chunk:
                        item = raw_items[idx]
                        with Image.open(item["path"]) as im:
                            im = ImageOps.exif_transpose(im).convert("RGB")
                            ow, oh = im.size
                            # Aspect-preserving resize + center crop to exact (bw, bh)
                            scale = max(bw / ow, bh / oh)
                            rw, rh = int(round(ow * scale)), int(round(oh * scale))
                            if (rw, rh) != (ow, oh):
                                im = im.resize((rw, rh), Image.Resampling.LANCZOS)
                            left = max(0, (rw - bw) // 2)
                            top = max(0, (rh - bh) // 2)
                            im = im.crop((left, top, left + bw, top + bh))
                            arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
                            t = torch.from_numpy(arr).permute(2, 0, 1)
                            batch_tensors.append(t)
                            meta_chunk.append((idx, oh, ow, top, left, bh, bw))

                    pixel_batch = torch.stack(batch_tensors, dim=0).to(device=device, dtype=torch.float32)
                    dist = vae.encode(pixel_batch).latent_dist
                    lat_batch = (dist.sample() * scaling_factor).to(dtype=torch.bfloat16).cpu()
                    for b_i, (idx, oh, ow, top, left, bh_, bw_) in enumerate(meta_chunk):
                        latents_by_idx[idx] = {
                            "latent": lat_batch[b_i],
                            "time_ids": torch.tensor([oh, ow, top, left, bh_, bw_], dtype=torch.bfloat16),
                            "bucket": (bw_, bh_),
                        }
                    done += len(chunk)
                    emit_event({"event": "cache", "phase": "latents", "done": done, "total": len(raw_items), "cache_hit": False})

        latents_data = [latents_by_idx[i] for i in range(len(raw_items))]
        tmp_cache = latent_cache_path.with_suffix(".pt.part")
        torch.save(latents_data, tmp_cache)
        tmp_cache.replace(latent_cache_path)
        log_line(f"Saved latent cache to {latent_cache_path.name}")

    # Completely unload VAE from GPU VRAM before Epoch 1!
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Helper: Encode Prompts with CLIP-L + CLIP-G (75-token chunking + clip_skip)
    # ------------------------------------------------------------------
    def encode_prompt_batch(
        prompts: list[str],
        te1: nn.Module,
        te2: nn.Module,
        no_grad: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = torch.inference_mode() if no_grad else torch.enable_grad()
        with ctx:
            # Tokenize up to 225 tokens (3 x 75-token chunks) for long captions
            max_chunks = 3
            chunk_len = 75

            def _encode_one(tok: Any, te: nn.Module, is_te2: bool) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
                bos = tok.bos_token_id
                eos = tok.eos_token_id
                pad = eos if is_te2 else (tok.pad_token_id if tok.pad_token_id is not None else eos)

                all_ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
                n_chunks = 1
                for ids in all_ids:
                    n_chunks = max(n_chunks, min(max_chunks, max(1, math.ceil(len(ids) / chunk_len))))

                chunk_embeds = []
                pooled_first = None
                for c_idx in range(n_chunks):
                    batch_ids = []
                    for ids in all_ids:
                        sub = ids[c_idx * chunk_len : (c_idx + 1) * chunk_len]
                        seq = [bos] + sub + [eos]
                        if len(seq) < 77:
                            seq = seq + [pad] * (77 - len(seq))
                        batch_ids.append(seq[:77])
                    input_ids = torch.tensor(batch_ids, dtype=torch.long, device=device)
                    out = te(input_ids, output_hidden_states=True)
                    if is_te2:
                        # SDXL CLIP-G always uses penultimate hidden state (-2) and pooled text_embeds (out[0])
                        hidden = out.hidden_states[-2]
                        if c_idx == 0:
                            pooled_first = out[0]
                    else:
                        # CLIP-L: penultimate (-2) for clip_skip=2 (Pony), or -2 standard SDXL
                        hs_idx = -2 if clip_skip >= 2 else -2
                        hidden = out.hidden_states[hs_idx]
                    chunk_embeds.append(hidden)

                return torch.cat(chunk_embeds, dim=1), pooled_first

            e1, _ = _encode_one(tokenizer, te1, is_te2=False)
            e2, pooled = _encode_one(tokenizer_2, te2, is_te2=True)
            prompt_embeds = torch.cat([e1, e2], dim=-1)
            return prompt_embeds, pooled  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Pass 2: Pre-cache Text Embeddings when Text Encoders are Frozen
    # ------------------------------------------------------------------
    # When train_te=False, pre-encode N variants per image (for tag shuffle/dropout)
    # so we get full caption regularization AND unload TEs to 0 MB VRAM!
    te_cache: Optional[list[list[tuple[torch.Tensor, torch.Tensor]]]] = None
    uncond_te_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    if not train_te:
        n_variants = 4 if (shuffle_tags or tag_dropout_rate > 0.0) else 1
        te_key = hashlib.sha256(
            f"te_v1|{dataset_sha}|{_file_fingerprint(ckpt_path)}|cs={clip_skip}|kt={keep_tokens}|"
            f"sh={int(shuffle_tags)}|td={tag_dropout_rate}|nv={n_variants}".encode("utf-8")
        ).hexdigest()[:20]
        te_cache_path = cache_root / f"te_{te_key}.pt"

        if te_cache_path.is_file():
            log_line(f"Text-Encoder cache HIT ({te_cache_path.name}) — skipping CLIP encoding!")
            emit_event({"event": "cache", "phase": "text_encoders", "done": len(raw_items), "total": len(raw_items), "cache_hit": True})
            loaded_te = torch.load(te_cache_path, map_location="cpu", weights_only=False)
            te_cache = loaded_te["variants"]
            uncond_te_cache = loaded_te["uncond"]
        else:
            log_line(f"Pre-encoding {len(raw_items)} captions ({n_variants} variant(s) each) with CLIP-L + CLIP-G...")
            text_encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
            text_encoder_2.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

            var_rng = random.Random(seed + 1337)
            ue, up = encode_prompt_batch([""], text_encoder, text_encoder_2, no_grad=True)
            uncond_te_cache = (ue[0].to(torch.bfloat16).cpu(), up[0].to(torch.bfloat16).cpu())

            te_cache = []
            for idx, item in enumerate(raw_items):
                cap = item["caption"]
                prompts_v = [cap]
                for _ in range(n_variants - 1):
                    prompts_v.append(
                        augment_caption(
                            cap,
                            keep_tokens=keep_tokens,
                            shuffle_tags=shuffle_tags,
                            tag_dropout_rate=tag_dropout_rate,
                            caption_dropout_rate=0.0,
                            rng=var_rng,
                        )
                    )
                pe, po = encode_prompt_batch(prompts_v, text_encoder, text_encoder_2, no_grad=True)
                variants_list = [
                    (pe[v].to(torch.bfloat16).cpu(), po[v].to(torch.bfloat16).cpu())
                    for v in range(len(prompts_v))
                ]
                te_cache.append(variants_list)
                if (idx + 1) % 8 == 0 or (idx + 1) == len(raw_items):
                    emit_event({"event": "cache", "phase": "text_encoders", "done": idx + 1, "total": len(raw_items), "cache_hit": False})

            tmp_te = te_cache_path.with_suffix(".pt.part")
            torch.save({"variants": te_cache, "uncond": uncond_te_cache}, tmp_te)
            tmp_te.replace(te_cache_path)
            log_line(f"Saved Text-Encoder cache to {te_cache_path.name}")

        # Completely delete frozen text encoders from VRAM before Epoch 1!
        del text_encoder, text_encoder_2
        text_encoder = None
        text_encoder_2 = None
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Move Cached Latents & TE Embeddings Directly Into GPU VRAM (< 2 GB)
    # Eliminates CPU -> GPU PCIe transfer overhead on every training step!
    # ------------------------------------------------------------------
    cache_bytes = sum(
        d["latent"].numel() * d["latent"].element_size() + d["time_ids"].numel() * d["time_ids"].element_size()
        for d in latents_data
    )
    if te_cache is not None:
        for vlist in te_cache:
            for pe, po in vlist:
                cache_bytes += pe.numel() * pe.element_size() + po.numel() * po.element_size()

    gpu_resident_cache = cache_bytes < (2 * 1024 ** 3)
    if gpu_resident_cache:
        for d in latents_data:
            d["latent"] = d["latent"].to(device=device, non_blocking=True)
            d["time_ids"] = d["time_ids"].to(device=device, non_blocking=True)
        if te_cache is not None:
            te_cache = [
                [(pe.to(device=device, non_blocking=True), po.to(device=device, non_blocking=True)) for pe, po in vlist]
                for vlist in te_cache
            ]
        if uncond_te_cache is not None:
            uncond_te_cache = (
                uncond_te_cache[0].to(device=device, non_blocking=True),
                uncond_te_cache[1].to(device=device, non_blocking=True),
            )
        log_line(f"Pinned {cache_bytes / (1024 ** 2):.1f} MB dataset cache directly in GPU VRAM (zero PCIe overhead)")

    # ------------------------------------------------------------------
    # 5. Prepare UNet (pure bf16 + Fused SDPA) & Inject Kohya-Compatible LoRA
    # ------------------------------------------------------------------
    unet.to(device=device, dtype=torch.bfloat16)
    unet.requires_grad_(False)
    unet.set_attn_processor(AttnProcessor2_0())
    if use_grad_ckpt:
        unet.enable_gradient_checkpointing()
    unet.train()

    if train_te and text_encoder is not None and text_encoder_2 is not None:
        text_encoder.to(device=device, dtype=torch.bfloat16)
        text_encoder_2.to(device=device, dtype=torch.bfloat16)
        text_encoder.requires_grad_(False)
        text_encoder_2.requires_grad_(False)
        if use_grad_ckpt:
            if hasattr(text_encoder, "gradient_checkpointing_enable"):
                text_encoder.gradient_checkpointing_enable()
            if hasattr(text_encoder_2, "gradient_checkpointing_enable"):
                text_encoder_2.gradient_checkpointing_enable()
        text_encoder.train()
        text_encoder_2.train()

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, kohya_name: str, rank: int, alpha: int) -> None:
            super().__init__()
            self.base = base
            self.kohya_name = kohya_name
            self.rank = rank
            self.alpha = float(alpha)
            self.scale = float(alpha) / float(rank)
            # Keep LoRA weights in fp32 for rock-solid optimizer precision (tiny VRAM footprint)
            self.lora_down = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32, device=device)
            self.lora_up = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32, device=device)
            nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_up.weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            lora_out = self.lora_up(self.lora_down(x.to(torch.float32))) * self.scale
            return base_out + lora_out.to(base_out.dtype)

    class LoRAConv2d(nn.Module):
        def __init__(self, base: nn.Conv2d, kohya_name: str, rank: int, alpha: int) -> None:
            super().__init__()
            self.base = base
            self.kohya_name = kohya_name
            self.rank = rank
            self.alpha = float(alpha)
            self.scale = float(alpha) / float(rank)
            self.lora_down = nn.Conv2d(
                base.in_channels,
                rank,
                kernel_size=base.kernel_size,
                stride=base.stride,
                padding=base.padding,
                dilation=base.dilation,
                groups=base.groups,
                bias=False,
                dtype=torch.float32,
                device=device,
            )
            self.lora_up = nn.Conv2d(
                rank,
                base.out_channels,
                kernel_size=(1, 1),
                stride=(1, 1),
                padding=(0, 0),
                bias=False,
                dtype=torch.float32,
                device=device,
            )
            nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_up.weight)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = self.base(x)
            lora_out = self.lora_up(self.lora_down(x.to(torch.float32))) * self.scale
            return base_out + lora_out.to(base_out.dtype)

    lora_modules: list[nn.Module] = []
    unet_params: list[nn.Parameter] = []
    te_params: list[nn.Parameter] = []

    def _inject_module(
        root: nn.Module,
        prefix: str,
        target_linear_suffixes: tuple[str, ...],
        allow_conv: bool,
        param_bucket: list[nn.Parameter],
    ) -> int:
        count = 0
        # Collect targets first so we don't mutate during named_modules() iteration
        targets: list[tuple[nn.Module, str, str, nn.Module]] = []
        for full_name, mod in root.named_modules():
            if not full_name:
                continue
            is_lin = isinstance(mod, nn.Linear) and full_name.endswith(target_linear_suffixes)
            is_conv = (
                allow_conv
                and isinstance(mod, nn.Conv2d)
                and any(k in full_name for k in ("resnets", "downsamplers", "upsamplers", "proj_in", "proj_out"))
            )
            if not (is_lin or is_conv):
                continue
            parts = full_name.split(".")
            parent = root
            for p in parts[:-1]:
                parent = getattr(parent, p)
            targets.append((parent, parts[-1], full_name, mod))

        for parent, attr, full_name, mod in targets:
            kohya_name = f"{prefix}_{full_name.replace('.', '_')}"
            if isinstance(mod, nn.Linear):
                wrapper: nn.Module = LoRALinear(mod, kohya_name, network_dim, network_alpha)
            else:
                wrapper = LoRAConv2d(mod, kohya_name, conv_dim, conv_alpha)  # type: ignore[arg-type]
            setattr(parent, attr, wrapper)
            lora_modules.append(wrapper)
            param_bucket.extend([wrapper.lora_down.weight, wrapper.lora_up.weight])  # type: ignore[attr-defined]
            count += 1
        return count

    unet_lin_suffixes = (
        "to_q", "to_k", "to_v", "to_out.0",
        "ff.net.0.proj", "ff.net.2",
        "proj_in", "proj_out",
    )
    n_unet_lora = _inject_module(unet, "lora_unet", unet_lin_suffixes, allow_conv=use_locon, param_bucket=unet_params)

    n_te_lora = 0
    if train_te and text_encoder is not None and text_encoder_2 is not None:
        te_lin_suffixes = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
        n_te_lora += _inject_module(text_encoder, "lora_te1", te_lin_suffixes, allow_conv=False, param_bucket=te_params)
        n_te_lora += _inject_module(text_encoder_2, "lora_te2", te_lin_suffixes, allow_conv=False, param_bucket=te_params)

    total_trainable = sum(p.numel() for p in unet_params) + sum(p.numel() for p in te_params)
    log_line(
        f"Injected {n_unet_lora} UNet LoRA modules"
        + (f" + {n_te_lora} TE LoRA modules" if n_te_lora else "")
        + f" ({total_trainable / 1e6:.2f}M trainable params, dim={network_dim}, alpha={network_alpha})"
    )

    # ------------------------------------------------------------------
    # 6. Build Optimizer & LR Scheduler (Fused CUDA AdamW default on >=32 GB)
    # ------------------------------------------------------------------
    opt_choice = str(cfg.get("optimizer") or ("adamw_fused" if vram_total_gb >= 32.0 else "adamw8bit")).lower()
    param_groups: list[dict[str, Any]] = [{"params": unet_params, "lr": unet_lr}]
    if te_params and te_lr > 0.0:
        param_groups.append({"params": te_params, "lr": te_lr})

    def _build_optimizer(name: str) -> torch.optim.Optimizer:
        if name == "prodigy":
            try:
                from prodigyopt import Prodigy
                for pg in param_groups:
                    pg["lr"] = 1.0
                return Prodigy(param_groups, lr=1.0, weight_decay=0.01, safeguard_warmup=True, use_bias_correction=True)
            except Exception as exc:
                log_line(f"Prodigy unavailable ({exc}); falling back to fused AdamW.")
                name = "adamw_fused"
        if name == "adafactor":
            try:
                from transformers import Adafactor
                return Adafactor(param_groups, scale_parameter=False, relative_step=False, warmup_init=False)
            except Exception as exc:
                log_line(f"Adafactor unavailable ({exc}); falling back to fused AdamW.")
                name = "adamw_fused"
        if name == "adamw8bit":
            try:
                import bitsandbytes as bnb
                return bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
            except Exception as exc:
                log_line(f"AdamW8bit unavailable ({exc}); falling back to fused AdamW.")
                name = "adamw_fused"
        try:
            return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8, fused=True)
        except Exception:
            return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)

    optimizer = _build_optimizer(opt_choice)
    log_line(f"Optimizer: {optimizer.__class__.__name__} (requested={opt_choice})")

    # Build bucketed step schedule to compute exact total_steps
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, item in enumerate(raw_items):
        buckets[(item["bucket_w"], item["bucket_h"])].append(idx)

    def build_epoch_batches(epoch_idx: int) -> list[list[int]]:
        ep_rng = random.Random(seed + epoch_idx * 10007)
        all_batches: list[list[int]] = []
        for _bkey, idxs in buckets.items():
            expanded = idxs * repeats
            ep_rng.shuffle(expanded)
            for s in range(0, len(expanded), batch_size):
                all_batches.append(expanded[s : s + batch_size])
        ep_rng.shuffle(all_batches)
        return all_batches

    steps_per_epoch = len(build_epoch_batches(0))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(round(total_steps * (warmup_pct / 100.0)))

    def _lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        if lr_scheduler_name == "constant_with_warmup":
            return 1.0
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        if lr_scheduler_name == "cosine_with_restarts":
            cycles = 2.0
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * ((progress * cycles) % 1.0))))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    # ------------------------------------------------------------------
    # Optional Resume from Checkpoint
    # ------------------------------------------------------------------
    start_epoch = 1
    global_step = 0
    resume_from = str(cfg.get("resume_from") or "").strip()
    if resume_from and Path(resume_from).is_file():
        log_line(f"Resuming training state from {resume_from}")
        ckpt_state = torch.load(resume_from, map_location=device, weights_only=False)
        mod_map = {m.kohya_name: m for m in lora_modules}  # type: ignore[attr-defined]
        for kname, wdict in ckpt_state.get("lora_weights", {}).items():
            if kname in mod_map:
                mod_map[kname].lora_down.weight.data.copy_(wdict["down"].to(device))
                mod_map[kname].lora_up.weight.data.copy_(wdict["up"].to(device))
        if "optimizer" in ckpt_state:
            optimizer.load_state_dict(ckpt_state["optimizer"])
        if "scheduler" in ckpt_state:
            lr_scheduler.load_state_dict(ckpt_state["scheduler"])
        start_epoch = int(ckpt_state.get("next_epoch", 1))
        global_step = int(ckpt_state.get("global_step", 0))

    # Precompute alphas_cumprod on GPU for Min-SNR gamma (no CPU sync!)
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
    num_train_timesteps = int(noise_scheduler.config.num_train_timesteps)

    def export_kohya_lora(filename: str, epoch_num: int, step_num: int) -> Path:
        tensors: dict[str, torch.Tensor] = {}
        for mod in lora_modules:
            kname = mod.kohya_name  # type: ignore[attr-defined]
            tensors[f"{kname}.lora_down.weight"] = mod.lora_down.weight.detach().to(torch.float16).cpu().contiguous()  # type: ignore[attr-defined]
            tensors[f"{kname}.lora_up.weight"] = mod.lora_up.weight.detach().to(torch.float16).cpu().contiguous()  # type: ignore[attr-defined]
            tensors[f"{kname}.alpha"] = torch.tensor(float(mod.alpha), dtype=torch.float32)  # type: ignore[attr-defined]

        metadata = {
            "ss_network_module": "networks.lora",
            "ss_network_dim": str(network_dim),
            "ss_network_alpha": str(network_alpha),
            "ss_base_model_version": "sdxl_base_v1-0",
            "ss_learning_rate": str(unet_lr),
            "ss_text_encoder_lr": str(te_lr),
            "ss_epoch": str(epoch_num),
            "ss_steps": str(step_num),
            "ss_resolution": f"({target_w}, {target_h})",
            "plinth_engine": "native",
            "plinth_dataset_sha256": dataset_sha,
            "plinth_training_goal": str(cfg.get("training_goal", "person")),
        }
        dest = output_dir / filename
        _save_safetensors_atomic(tensors, metadata, dest)
        return dest

    def save_resume_state(next_epoch: int, step_num: int) -> None:
        state_path = output_dir / "resume_state.pt"
        tmp_path = output_dir / ".resume_state.pt.part"
        lora_w = {
            m.kohya_name: {  # type: ignore[attr-defined]
                "down": m.lora_down.weight.detach().cpu(),  # type: ignore[attr-defined]
                "up": m.lora_up.weight.detach().cpu(),  # type: ignore[attr-defined]
            }
            for m in lora_modules
        }
        torch.save(
            {
                "lora_weights": lora_w,
                "optimizer": optimizer.state_dict(),
                "scheduler": lr_scheduler.state_dict(),
                "next_epoch": next_epoch,
                "global_step": step_num,
            },
            tmp_path,
        )
        tmp_path.replace(state_path)

    # ------------------------------------------------------------------
    # 7. High-Speed Training Loop (Zero Per-Step GPU Sync Stalls!)
    # ------------------------------------------------------------------
    emit_every = max(1, min(10, total_steps // 100))
    ema_loss: Optional[float] = None
    loss_accum = torch.zeros((), device=device, dtype=torch.float32)
    accum_count = 0
    t_train_start = time.perf_counter()
    t_last_emit = t_train_start
    steps_since_start = 0

    all_trainable_params = unet_params + te_params
    cap_rng = random.Random(seed + 99991)

    log_line(f"Starting Epoch {start_epoch}/{epochs} ({total_steps} total steps, emit every {emit_every} steps)")
    emit_event(
        {
            "event": "started",
            "total_steps": total_steps,
            "total_epochs": epochs,
            "gpu_name": gpu_name,
            "vram_total_gb": round(vram_total_gb, 1),
            "grad_checkpointing": use_grad_ckpt,
            "gpu_resident_cache": gpu_resident_cache,
            "optimizer": optimizer.__class__.__name__,
        }
    )

    stopped_early = False
    for epoch in range(start_epoch, epochs + 1):
        batches = build_epoch_batches(epoch)
        for batch_idxs in batches:
            if should_stop():
                stopped_early = True
                break

            optimizer.zero_grad(set_to_none=True)

            # Assemble batch (already GPU-resident if cache < 2 GB!)
            if gpu_resident_cache:
                latents = torch.stack([latents_data[i]["latent"] for i in batch_idxs], dim=0)
                time_ids = torch.stack([latents_data[i]["time_ids"] for i in batch_idxs], dim=0)
            else:
                latents = torch.stack([latents_data[i]["latent"] for i in batch_idxs], dim=0).to(device, non_blocking=True)
                time_ids = torch.stack([latents_data[i]["time_ids"] for i in batch_idxs], dim=0).to(device, non_blocking=True)

            bsz = latents.shape[0]

            if te_cache is not None and uncond_te_cache is not None:
                pe_list = []
                po_list = []
                for idx in batch_idxs:
                    if caption_dropout_rate > 0.0 and cap_rng.random() < caption_dropout_rate:
                        pe, po = uncond_te_cache
                    else:
                        vlist = te_cache[idx]
                        pe, po = vlist[cap_rng.randrange(len(vlist))]
                    pe_list.append(pe)
                    po_list.append(po)
                # Pad prompt_embeds sequence length within batch if chunk counts differ
                max_seq = max(t.shape[0] for t in pe_list)
                if any(t.shape[0] != max_seq for t in pe_list):
                    pe_list = [
                        F.pad(t, (0, 0, 0, max_seq - t.shape[0])) if t.shape[0] < max_seq else t
                        for t in pe_list
                    ]
                prompt_embeds = torch.stack(pe_list, dim=0)
                pooled_embeds = torch.stack(po_list, dim=0)
                if not gpu_resident_cache:
                    prompt_embeds = prompt_embeds.to(device, non_blocking=True)
                    pooled_embeds = pooled_embeds.to(device, non_blocking=True)
            else:
                # Live TE training forward pass
                prompts = [
                    augment_caption(
                        raw_items[i]["caption"],
                        keep_tokens=keep_tokens,
                        shuffle_tags=shuffle_tags,
                        tag_dropout_rate=tag_dropout_rate,
                        caption_dropout_rate=caption_dropout_rate,
                        rng=cap_rng,
                    )
                    for i in batch_idxs
                ]
                prompt_embeds, pooled_embeds = encode_prompt_batch(
                    prompts, text_encoder, text_encoder_2, no_grad=False  # type: ignore[arg-type]
                )

            # Sample noise & timesteps directly on GPU
            noise = torch.randn_like(latents)
            if noise_offset > 0.0:
                noise = noise + noise_offset * torch.randn(
                    (bsz, latents.shape[1], 1, 1), device=device, dtype=latents.dtype
                )
            timesteps = torch.randint(0, num_train_timesteps, (bsz,), device=device, dtype=torch.long)

            # Fast GPU-only add_noise using precomputed alphas_cumprod
            alpha_t = alphas_cumprod[timesteps].view(bsz, 1, 1, 1)
            sqrt_alpha = alpha_t.sqrt().to(latents.dtype)
            sqrt_one_minus_alpha = (1.0 - alpha_t).sqrt().to(latents.dtype)
            noisy_latents = sqrt_alpha * latents + sqrt_one_minus_alpha * noise

            if pred_type == "v_prediction":
                target = sqrt_alpha * noise - sqrt_one_minus_alpha * latents
            else:
                target = noise

            added_cond_kwargs = {
                "text_embeds": pooled_embeds.to(torch.bfloat16),
                "time_ids": time_ids.to(torch.bfloat16),
            }

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=prompt_embeds.to(torch.bfloat16),
                    added_cond_kwargs=added_cond_kwargs,
                ).sample

            # Compute per-sample loss in fp32 for stability + Min-SNR Gamma
            if loss_type == "huber":
                per_elem = F.huber_loss(model_pred.float(), target.float(), reduction="none", delta=0.1)
            else:
                per_elem = F.mse_loss(model_pred.float(), target.float(), reduction="none")
            per_sample = per_elem.mean(dim=(1, 2, 3))

            if min_snr_gamma > 0.0:
                snr = alpha_t.view(bsz) / (1.0 - alpha_t.view(bsz)).clamp(min=1e-8)
                gamma_t = torch.full_like(snr, min_snr_gamma)
                if pred_type == "v_prediction":
                    snr_weight = torch.minimum(snr, gamma_t) / (snr + 1.0)
                else:
                    snr_weight = torch.minimum(snr, gamma_t) / snr.clamp(min=1e-8)
                loss = (per_sample * snr_weight).mean()
            else:
                loss = per_sample.mean()

            loss.backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=1.0)
            optimizer.step()
            lr_scheduler.step()

            global_step += 1
            steps_since_start += 1
            loss_accum = loss_accum + loss.detach()
            accum_count += 1

            now = time.perf_counter()
            if (
                accum_count >= emit_every
                or (now - t_last_emit) >= 1.5
                or global_step >= total_steps
            ):
                avg_loss = float((loss_accum / float(accum_count)).item())
                grad_norm = float(grad_norm_t.item()) if isinstance(grad_norm_t, torch.Tensor) else float(grad_norm_t)
                ema_loss = avg_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * avg_loss)
                loss_accum.zero_()
                accum_count = 0

                elapsed = max(1e-3, now - t_train_start)
                steps_per_sec = steps_since_start / elapsed
                step_ms = 1000.0 / max(1e-6, steps_per_sec)
                rem_steps = max(0, total_steps - global_step)
                eta_sec = rem_steps / max(1e-6, steps_per_sec)
                vram_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
                cur_lrs = lr_scheduler.get_last_lr()

                emit_event(
                    {
                        "event": "step",
                        "step": global_step,
                        "total_steps": total_steps,
                        "epoch": epoch,
                        "total_epochs": epochs,
                        "stage": "Training",
                        "loss": round(avg_loss, 5),
                        "ema_loss": round(ema_loss, 5),
                        "grad_norm": round(grad_norm, 4),
                        "unet_lr": cur_lrs[0] if cur_lrs else unet_lr,
                        "te_lr": cur_lrs[1] if len(cur_lrs) > 1 else 0.0,
                        "vram_gb": round(vram_gb, 2),
                        "step_ms": round(step_ms, 1),
                        "steps_per_sec": round(steps_per_sec, 2),
                        "eta_sec": round(eta_sec, 1),
                    }
                )
                t_last_emit = now

        if stopped_early:
            break

        # End of epoch: save Kohya-compatible LoRA (< 1s, LoRA tensors only!)
        if (epoch % save_every == 0) or (epoch == epochs):
            fname = f"{slug}-{epoch:06d}.safetensors" if epoch < epochs else f"{slug}.safetensors"
            saved_path = export_kohya_lora(fname, epoch, global_step)
            size_mb = round(saved_path.stat().st_size / (1024 * 1024), 1)
            log_line(f"Saved epoch {epoch}/{epochs}: {saved_path.name} ({size_mb} MB)")
            emit_event(
                {
                    "event": "epoch_saved",
                    "epoch": epoch,
                    "filename": saved_path.name,
                    "size_mb": size_mb,
                }
            )

    if stopped_early:
        partial_name = f"{slug}-step{global_step:05d}.safetensors"
        saved_path = export_kohya_lora(partial_name, epoch, global_step)
        save_resume_state(epoch, global_step)
        size_mb = round(saved_path.stat().st_size / (1024 * 1024), 1)
        log_line(f"Stopped early cleanly — saved {saved_path.name} ({size_mb} MB) + resume_state.pt")
        emit_event(
            {
                "event": "stopped",
                "step": global_step,
                "filename": saved_path.name,
                "size_mb": size_mb,
            }
        )
    else:
        save_resume_state(epochs + 1, global_step)
        total_sec = time.perf_counter() - t_train_start
        log_line(f"Training completed in {total_sec:.1f}s ({global_step} steps, {global_step / max(1e-3, total_sec):.2f} it/s)")
        emit_event(
            {
                "event": "completed",
                "step": global_step,
                "total_steps": total_steps,
                "elapsed_sec": round(total_sec, 1),
            }
        )

    # Clean VRAM release before exit
    del unet, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Plinth Native SDXL/Pony LoRA Training Worker")
    parser.add_argument("--config", required=True, help="Path to JSON training config file")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    try:
        rc = run_training(cfg)
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        emit_event({"event": "error", "message": str(exc)})
        sys.exit(1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
