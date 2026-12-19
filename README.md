# SDXL LoRA Studio

A modern, gallery-first **SDXL & Pony LoRA dataset builder and Kohya_ss trainer** built for fresh 100 GB RunPod GPU pods—paired side-by-side with **Forge Neo** so every finished LoRA epoch is ready to test in seconds.

## Features

- **4-Step Alabaster Gallery Workflow:** Setup & Model → Upload & Crop → Local JoyCaption & Captions → Train, Test & Download.
- **Any SDXL Checkpoint (Pony, Standard SDXL, Illustrious):** Defaults to **RealTastic Pro v2.0** (Civitai version `3522815`, baked-in VAE), with one-click optional **SDXL FP16-Fix VAE** download from Hugging Face or custom `.safetensors` selection.
- **Session-Only Civitai API Key:** Entered in the UI for each pod session and held **strictly in backend RAM**—never written to disk, TOML configs, logs, or git.
- **Interactive Cropper Before Tagging:** Custom pixel Width × Height inputs (default `832 × 1152`), one-click **Flip (⇄) Portrait/Landscape** toggle (global and per-photo), SDXL presets, auto-snap to multiple of 64, upscale warnings, and automatic blur / low-res / near-duplicate checks.
- **Goal-Aware Dataset Guide & Auto-Scaler:** Tailors recommended photo counts, tag stripping, repeats, learning rates, LoCon conv layers, and GPU VRAM safety flags (`nvidia-smi`) across **Person / Character**, **Detail / Feature**, **Style / Lighting**, and **Pose / Concept**.
- **Local JoyCaption Beta One (Uncensored SFW/NSFW):** Runs `fancyfeast/llama-joycaption-beta-one-hf-llava` (4-bit quantized) in an isolated subprocess so **100% of GPU VRAM is freed** before Kohya starts training.
- **Live Kohya Training + Forge Neo Handoff:** Streams step/epoch/loss progress and per-epoch sample previews, supports **Stop Training** (keeping all saved epochs), symlinks every epoch directly into Forge Neo's `models/Lora` folder, copies ready-to-paste `<lora:filename:0.8>` prompts, and exports/re-imports **Dataset + Captions ZIP** backups.

---

## RunPod Template Setup (Fresh 100 GB Pod, No Network Volume)

Create a new RunPod Pod Template with these exact settings:

| Field | Value |
| --- | --- |
| **Container Image** | `ghcr.io/ashleykleynhans/kohya:cu128-py311-28.1.0` |
| **Container Disk** | `50 GB` (or `100 GB` if not using a pod volume) |
| **Volume Disk** | `100 GB` mounted at `/workspace` |
| **Expose HTTP Ports** | `8080, 7860` |
| **Docker Command** | `bash -c "git clone --depth 1 https://github.com/GBMe-Build/sdxl-lora-studio.git /workspace/sdxl-lora-studio 2>/dev/null || git -C /workspace/sdxl-lora-studio pull --ff-only; bash /workspace/sdxl-lora-studio/runpod/start.sh"` |

Once the pod boots:
1. Open **HTTP Service Port `8080`** for **SDXL LoRA Studio** (ready in ~15–30 seconds).
2. Open **HTTP Service Port `7860`** (or click **Open Forge Neo ↗** inside Step 4) for **Forge Neo** (installs in the background in ~2–3 minutes).

Forge Neo automatically comes with two extensions pre-installed: [CivitAI Browser Neo](https://github.com/eduardoabreu81/sd-civitai-browser-neo) for browsing and downloading Civitai models, and [NeoMerger](https://github.com/AkiumAI/NeoMerger) for merging checkpoints and baking LoRAs in.

---

## Local Development & Testing

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pytest -v
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8080
```
