# Plinth

**Plinth** is an all-in-one native **SDXL studio** for image generation, LoRA training, strict-fidelity upscaling, model management, and checkpoint/LoRA merging — built on PyTorch, Diffusers, and FastAPI with a zero-build web UI.

Plinth supports **Standard SDXL**, **Pony**, and **Illustrious / NoobAI** checkpoints with automatic model-family detection, family-adaptive defaults, and automatic GPU VRAM adaptation.

---

## Key Features

### 1. Generate Studio (Plinth Native)
- **Single-file SDXL generation** (Standard SDXL, Pony, Illustrious/NoobAI, plus SD 1.5 compatibility) with automatic model-family detection and `CLIP Skip: Auto` (`1` on Standard SDXL, `2` on Pony/Illustrious).
- **Hires Fix** with configurable scale, steps, denoising strength, CFG, and upscaler (`None`, Latent, Lanczos, or installed ESRGAN/DAT2/RealPLKSR/HAT upscalers).
- **Face Detailer** (YOLOv8 face detection + per-face crop inpainting pass) for crisp portraits at any distance.
- **LoRA & Module Overrides** — stack local LoRAs and freshly trained project epochs with trigger-word chips, plus external VAE / CLIP-L / CLIP-G overrides.
- **Live Preference Steering (Taste & Ratings)** — thumbs-up / thumbs-down ratings across Generate, Gallery, Lightbox, and Epoch Previews feed non-destructive pooled-embedding steering on the base pass, with portable `.zip` Export / Import-Merge.
- **Epoch × Weight Grid**, **Prompt Stress-Test**, **PNG Info** recipe extraction, and a searchable **Persistent Gallery**.

### 2. Native LoRA Trainer
- **4-step guided workflow:** Project Setup → Interactive Cropper & Dataset Snapshots → JoyCaption Beta One Family-Adaptive Tagging → Live Training & Epoch Previews.
- **Goal-tuned presets:**
  - **Person / Character** — identity-preserving tag stripping, SNR-scheduled pseudo-Huber loss, face-weighted loss mask, EMA, and tag shuffling.
  - **Detail / Feature** — LoCon (`dim 32 / alpha 16`, `conv 16 / 8`), SNR pseudo-Huber loss, IP noise regularization, and tag shuffling.
  - **Style / Lighting** — SNR pseudo-Huber loss, IP noise regularization, tag shuffling, and family-aware TE LR/freeze scheduling.
  - **Pose / Concept** — posture/angle tag stripping with uniform block learning.
- **Hybrid Diffusion-DPO + SFT Training from Ratings** — create a new preference LoRA or continue an existing `.safetensors` LoRA directly from your thumbs-up / thumbs-down ratings with zero-VRAM reference passes and optional dataset replay mixing.
- **Manifest-keyed latent & text-encoder caching** for instant repeat-run starts, plus automatic VRAM tiering (12 GB → 48 GB+ GPUs).

### 3. Strict-Fidelity Upscale
- Dedicated tile-based upscaling using Spandrel (`DAT2`, `RealPLKSR`, `HAT`, `SwinIR`, `ESRGAN`) with optional subtle diffusion refinement and before/after comparison slider.

### 4. Models Browser & Library
- **Installed Models** — header-only `.safetensors` inspection (architecture, subfamily, dtype, embedded trigger words), preview thumbnails, sidecar metadata, and chunked browser uploads with automatic category routing.
- **Browse CivitAI** — search, filter, inspect versions/trigger words, and download directly to your library (with graceful HTTP 451 regional-notice handling).
- **Browse Hugging Face** — search SDXL/Pony/Illustrious checkpoints, LoRAs, VAEs, and upscalers with single-click downloads and optional HF token support.

### 5. Checkpoint & LoRA Merge
- Full **SuperMerger-parity** merging: Weighted Sum, Add Difference, Cosine / SLERP, Per-Block Weights (SDXL 20-block sliders + presets), LoRA baking into checkpoints, LoRA-to-LoRA merge, and safetensors metadata inspection/cleaning.

---

## Requirements

- **OS:** Linux (Ubuntu 22.04+ recommended)
- **GPU:** NVIDIA CUDA GPU (12 GB+ VRAM recommended; 24–48 GB ideal for fast SDXL LoRA training)
- **Python:** 3.10+
- **Disk:** 30 GB+ free space for checkpoints, LoRAs, and training caches

---

## Quick Start (Local CUDA / Linux)

```bash
git clone https://github.com/GBMe-Build/plinth.git
cd plinth

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Optional: set workspace storage root (defaults to /workspace if writable, else ./workspace)
export PLINTH_WORKSPACE_DIR="$(pwd)/workspace"

uvicorn app.main:app --host 0.0.0.0 --port 7865
```

Open **`http://localhost:7865`** in your browser.

---

## Quick Start (RunPod)

1. Deploy a CUDA PyTorch pod with port **`7865`** exposed and a persistent volume mounted at `/workspace`.
2. In the pod terminal, run:

```bash
git clone https://github.com/GBMe-Build/plinth.git /workspace/sdxl-lora-studio
bash /workspace/sdxl-lora-studio/runpod/start.sh
```

`runpod/start.sh` sets up the Python environment, installs dependencies, and launches Plinth on port `7865`.

---

## Running Tests

```bash
.venv/bin/pytest -q
```

---

## License

MIT
