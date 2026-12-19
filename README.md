# Plinth

A modern, gallery-first **Generate · LoRA Trainer · PNG Info** studio built for RunPod GPU pods—combining an Alabaster Gallery Light overlay for **Forge Neo** with an end-to-end **SDXL & Pony LoRA dataset builder and Kohya_ss trainer**.

## Features

- **Unified Top-Bar Workspace (`Generate` | `LoRA Trainer` | `PNG Info`):** Switch cleanly between image generation, LoRA dataset/training workflows, and PNG metadata inspection—plus one-click **Open Forge Neo ↗** for the native Forge UI on port `7860`.
- **Generate Studio (Forge Neo Overlay):** Checkpoint switcher, LoRA picker + active LoRA chips with weight sliders (including trained project epochs), Sampler & Scheduler selectors, SDXL resolution pills, keyboard shortcuts (`Ctrl/Cmd+Enter` to generate, `Ctrl/Cmd+↑/↓` to adjust prompt weights in `0.1` steps), full **Hires Fix** controls + on-demand **Apply Hires Fix** on every gallery image, and **Quick Epoch Compare** for side-by-side LoRA epoch grids.
- **PNG Info Inspector:** Drop any A1111/Forge PNG to parse prompts, LoRAs, sampler, scheduler, resolution, steps, CFG, seed, and Hires Fix settings locally via Pillow (works even while Forge Neo is offline), with one-click **Send to Generate**.
- **Interactive Cropper Before Tagging:** Instant Previous/Next & thumbnail switching with background ordered saves, **Auto-Match Orientations** (`1152×832` landscape / `832×1152` portrait), **Keep full resolution (crop to aspect ratio only)** mode, live **Apply Crops** progress bar, upscale warnings, and automatic blur / low-res / near-duplicate checks.
- **Local JoyCaption Beta One (Uncensored SFW/NSFW):** Runs `fancyfeast/llama-joycaption-beta-one-hf-llava` (4-bit quantized) in an isolated subprocess so **100% of GPU VRAM is freed** before Kohya starts training.
- **Live Kohya Training + Forge Neo Handoff:** Streams step/epoch/loss progress, flicker-free incremental sample previews, high-contrast training log drawer with **Copy Log**, smart auto-follow, and **Jump to Latest ↓**, symlinks every epoch directly into Forge Neo's `models/Lora` folder, and exports/re-imports **Dataset + Captions ZIP** backups.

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
1. Open **HTTP Service Port `8080`** for **Plinth** (ready in ~15–30 seconds).
2. Forge Neo installs and launches in the background on **port `7860`** with `--api` enabled (streaming setup & startup logs to both RunPod Container Logs and `/workspace/logs/forge-neo.log`).

Forge Neo automatically comes with two extensions pre-installed: [CivitAI Browser Neo](https://github.com/eduardoabreu81/sd-civitai-browser-neo) for browsing and downloading Civitai models, and [NeoMerger](https://github.com/AkiumAI/NeoMerger) for merging checkpoints and baking LoRAs in.

---

## Local Development & Testing

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pytest -v
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8080
```
