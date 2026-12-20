# Plinth

A modern, gallery-first **Generate · LoRA Trainer · Merge · Models · PNG Info** studio built for RunPod GPU pods — powered **100% natively by Plinth Native** (no Forge Neo required) alongside an end-to-end **SDXL & Pony LoRA dataset builder and Kohya_ss trainer**.

## Features

- **Unified Top-Bar Workspace (`Generate` | `LoRA Trainer` | `Merge` | `Models` | `PNG Info`):** Switch cleanly between native image generation, LoRA dataset/training workflows, checkpoint/LoRA merging, CivitAI/local model management, and PNG metadata inspection — all on a single port (`8080`).
- **Plinth Native Generation Engine:** Runs in Kohya's Python subprocess with isolated `compel` & `spandrel` extras (`/workspace/plinth/native_extras`), supporting SDXL / Pony / SD 1.5 single-file checkpoints, external **VAE** & **CLIP-L / CLIP-G** overrides, prompt weighting (`Ctrl/Cmd+↑/↓`), CLIP Skip, instant LoRA hot-swapping, live denoising previews, instant mid-step **Stop**, native 2-pass **Hires Fix** + on-demand **Apply Hires Fix**, and built-in **Face Detailer**.
- **LoRA Evaluation Lab & Persistent Searchable Gallery:** Run **Epoch × Weight** matrices and **Prompt Stress-Tests** with zero checkpoint reloads, and browse all past generations on disk in **Gallery History** with paginated lazy loading and one-click **Reuse Settings**.
- **Native Merge & Models Tabs:** Merge checkpoints, bake VAEs/Text Encoders or LoRAs, **Save Current Active Model**, browse/download from CivitAI with multi-connection `aria2c` / 8-thread downloads, and manage local models with saved trigger words & recommended weights.
- **PNG Info Inspector:** Drop any A1111/Plinth PNG to parse prompts, LoRAs, sampler, scheduler, resolution, steps, CFG, seed, and Hires Fix settings locally via Pillow, with one-click **Send to Generate**.
- **Interactive Cropper & Local JoyCaption Beta One:** Auto-Match Orientations (`1152×832` / `832×1152`), Keep Full Resolution mode, 4-bit local JoyCaption Beta One with automatic GPU handoff (unloading Plinth Native to 0 MB VRAM before JoyCaption or Kohya training starts), and live Kohya training progress.

---

## RunPod Template Setup (Fresh 100 GB Pod, No Network Volume)

Create a new RunPod Pod Template with these exact settings:

| Field | Value |
| --- | --- |
| **Container Image** | `ghcr.io/ashleykleynhans/kohya:cu128-py311-28.1.0` |
| **Container Disk** | `50 GB` (or `100 GB` if not using a pod volume) |
| **Volume Disk** | `100 GB` mounted at `/workspace` |
| **Expose HTTP Ports** | `8080` |
| **Docker Command** | `bash -c "git clone --depth 1 https://github.com/GBMe-Build/plinth.git /workspace/sdxl-lora-studio 2>/dev/null || git -C /workspace/sdxl-lora-studio pull --ff-only; bash /workspace/sdxl-lora-studio/runpod/start.sh"` |

Once the pod boots, open **HTTP Service Port `8080`** for **Plinth** (ready in ~15–30 seconds — no Forge Neo install or port 7860 wait).

---

## Local Development & Testing

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pytest -v
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8080
```
