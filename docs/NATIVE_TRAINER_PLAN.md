# Plinth Native Trainer, Dataset Portability & Merge Goal Presets — Build Plan

> **Status:** Planning & Codebase Audit (no application code modified yet)  
> **Repo:** `GBMe-Build/plinth` (`/workspace/sdxl-lora-studio`)  
> **Target Environment:** RunPod L40S (48 GB VRAM), Plinth Native (Forge-free), single-GPU `gpu_coordinator.py` handoff

---

## Executive Summary

This plan covers four interconnected upgrades requested for Plinth:

1. **Phase A — Dataset Export/Import Audit & Fixes + Export-to-Pod Snapshots + LoRA Download Polish:** Fix 8 concrete bugs/gaps in the current ZIP export/import pipeline so exported datasets are **exact bit-for-bit copies** (images, captions, trigger word, goal, settings, SHA-256 verified), add **Export to Pod** (`/workspace/plinth/datasets/<snapshot>`) for instant local cloning/A-B tuning runs without browser round-trips, and polish finished LoRA downloads.
2. **Phase B — Merge Page Goal Presets (Checkpoint Merge & LoRA Bake-in):** Add one-click conceptual presets (**Person / Likeness**, **Skin & Eye Details**, **Pose & Action / Composition**, **Style & Lighting**, **Balanced**) using the exact 20 SDXL/Pony UNet blocks + Text Encoders weight in `app/services/merge_catalog.py`.
3. **Phase C — Native Plinth Training Engine (Side-by-Side with Kohya):** Build a clean-room PyTorch + `diffusers` SDXL/Pony LoRA trainer (`native_train_worker.py` + `native_trainer.py`) behind a **Training Engine toggle (`Kohya` | `Plinth Native`)** with **Goal-Specialized Training Routines & Multi-Stage Timelines** (block-targeted LoRA training, staged TE freezing, noise-timestep weighting, dataset-hash latent caching, native per-epoch previews, and structured JSON telemetry).
4. **Phase D — Side-by-Side A/B Verification & Optional Kohya Sunset:** Concrete protocol for verifying Plinth Native matches or beats Kohya on identical pod-snapshot datasets via Eval Lab's Epoch × Weight Grid before ever retiring Kohya and moving to a clean PyTorch base image.

### Guiding Principles (consistent with `docs/NATIVE_ENGINE_PLAN.md`)
- **Zero breakage to Kohya while A/B testing:** Never upgrade/downgrade Kohya's pinned `torch`/`diffusers`/`transformers` in `/venv` or `/venvs/kohya_ss`. Any optional extra goes into `/workspace/plinth/native_extras`.
- **Single-GPU 0-MB VRAM handoff:** Every heavy GPU task goes through `gpu_coordinator.py` so Native Generate unloads cleanly before training or captioning starts.
- **Atomic file writes:** Snapshots, ZIPs, checkpoints, and LoRA `.safetensors` write to hidden `.part`/temp paths and rename atomically on completion.
- **Single source of truth for SDXL blocks:** `classify_sdxl_key()` in `app/services/merge_catalog.py` already maps both checkpoint keys and Kohya/PEFT/diffusers UNet LoRA keys (`down_blocks`, `mid_block`, `up_blocks`, `lora_unet_*`, `lora_te*`) to the 20 SDXL blocks (`BASE`, `IN00–IN08`, `MID`, `OUT00–OUT08`). Both the Merge Page Goal Presets and the Native Trainer's block-targeted routines will share it.

---

## Phase A — Audit & Fix Dataset Export/Import + Export-to-Pod + LoRA Download

### A.1 Codebase Audit: Concrete Bugs & Gaps Found

Audited files: `app/main.py`, `app/services/imaging.py`, `app/state.py`, `app/config.py`, `app/static/app.js`, `app/static/index.html`.

| # | Severity | Location | Concrete Bug / Gap |
|---|----------|----------|--------------------|
| 1 | **High** | `app/main.py:698-729` & `app/services/imaging.py:349-426` | **Manifest metadata is discarded on import.** `export_dataset_zip()` writes `trigger_word`, `model_family`, `training_goal`, `focus_note`, `target_width`, `target_height`, and `project_name` into `dataset_manifest.json`. `import_dataset_zip()` parses and returns `"manifest"`, but `api_import_dataset_zip()` never applies any of it to `project` (nor returns it to the UI). Furthermore, `export_dataset_zip()` omits `use_pony_score_tags`, `tags_only_captions`, `keep_full_resolution`, `training_overrides`, `sample_prompts`, `base_model_path`, `vae_mode`, `vae_path`, and per-image `cropped_width`/`cropped_height`/`crop`/`original_filename`. |
| 2 | **High** | `app/services/imaging.py:340-346` | **Stale/deleted files in `subset_dir` leak into exported ZIP.** `export_dataset_zip()` loops over `subset_dir.iterdir()` instead of exporting only active `project["images"]`. Any deleted image, orphaned `.txt`, or prior re-crop with a different extension (`.png` vs `.jpg`) gets bundled into the ZIP, breaking exact dataset copies. |
| 3 | **High** | `app/main.py:704-720` | **Hardcoded `image_count=20` subset path & orphaned prior images on import.** `api_import_dataset_zip()` computes `repeats` using a hardcoded `image_count=20` before inspecting the ZIP, then overwrites `project["cropped_dir"] = str(subset_dir)` while appending `result["images"]` to `project["images"]`. If the project already had images under a different `cropped_dir` (different repeats or trigger word), those prior images are silently orphaned on disk. |
| 4 | **High** | `app/services/imaging.py:368-379` | **Silent filename & stem collisions on import.** Files are flattened by `Path(info.filename).name` and written straight to `raw_dir / safe_name` and `subset_dir / safe_name` without checking existing files. Importing into a non-empty project (or a ZIP with nested folders containing duplicate basenames like `a/001.png` and `b/001.png`) silently overwrites files and creates duplicate `cropped_filename` records. Also, `extracted_images[stem]` keys by stem only, so `photo.png` and `photo.jpg` collide and drop one image. |
| 5 | **High** | `app/services/imaging.py:397-419` | **Manifest-only captions never written to `.txt` on disk.** When a `.txt` file is missing in the ZIP but `dataset_manifest.json` has `caption_raw`, `import_dataset_zip()` populates `caption_raw` in `project.json` without writing `<stem>.txt` to `subset_dir`. The UI displays a caption while Kohya/trainer sees none. Conversely, when importing an external Kohya ZIP (images + `.txt`, no manifest), `caption_sentence` and `caption_tags` stay empty (`""` / `[]`). |
| 6 | **Medium** | `app/services/imaging.py:310,348` & `app/main.py:690,702` | **Full ZIP buffered in RAM on both export and import.** Export builds the whole ZIP in `io.BytesIO()` and returns `Response(content=zip_bytes)`; import runs `await file.read()`. Large full-res PNG datasets (500 MB–1.5 GB) spike RAM 2–3× and have no uncompressed size cap (zip-bomb protection). |
| 7 | **Medium** | `app/static/app.js:1990-2018` & `app/static/index.html:976` | **Incomplete frontend state sync & raw 400 error on export click.** After `import-zip`, `app.js` updates `state.project.images` and `state.readiness` but never updates `state.project.cropped_dir`, never refreshes Step 3 captions (`renderCaptionList()`), never refreshes Step 4 training plan, and never applies restored manifest settings to Step 1 form fields. Also, `#downloadDatasetZipBtn` is a plain `<a>` link, so clicking it before crops exist navigates the browser to a raw JSON 400 page. |
| 8 | **Medium** | `app/services/imaging.py:409-410` | **Resolution metadata distortion & no integrity verification.** On import, `target_width`/`target_height` are overwritten with actual image `w, h` (ignoring `keep_full_resolution` intent), `cropped_width`/`cropped_height` are omitted, and there are no SHA-256 checksums to verify bit-for-bit equality between source and imported datasets. |
| 9 | **Low (Polish)** | `app/main.py:1084-1097` & `app/static/app.js:1825-1834` | **LoRA Download works via streaming `FileResponse`, with minor gaps.** `api_download_epoch()` already streams from disk with `Path(filename).name` sanitization, but: (a) `app.js:1825` still shows stale `"Linked to Forge Neo"` / `"Copy Forge Prompt"` labels; (b) the download `<a>` lacks the `download` attribute; (c) no companion `.plinth.json` metadata download; (d) `api_download_epoch` should restrict extensions to `{".safetensors", ".json"}`. |

---

### A.2 Fixes for Exact Bit-for-Bit Dataset Portability (ZIP v2)

1. **Manifest schema `plinth-dataset-v2`** (backward-compatible with `sdxl-lora-studio-dataset-v1` and plain Kohya image+`.txt` ZIPs):
   - `format`: `"plinth-dataset-v2"`, `exported_at`, `dataset_sha256` (deterministic hash over sorted `filename + image_sha256 + caption_sha256`).
   - `project`: `name`, `trigger_word`, `model_family`, `training_goal`, `focus_note`, `target_width`, `target_height`, `use_pony_score_tags`, `tags_only_captions`, `keep_full_resolution`, `training_overrides`, `sample_prompts`, `vae_mode`.
   - `images[]`: exact `cropped_filename`, `original_filename`, `image_sha256`, `caption_sha256`, `cropped_width`, `cropped_height`, `target_width`, `target_height`, `crop`, `caption_sentence`, `caption_tags`, `caption_raw`.
2. **Export only active project images & stream from temp file:**
   - Iterate strictly over `[img for img in project["images"] if img.get("cropped") and img.get("cropped_filename")]`.
   - Write ZIP to a temp file (`tempfile.NamedTemporaryFile`) with `ZIP_STORED` for already-compressed images (`.png`/`.jpg`/`.webp`) and `ZIP_DEFLATED` for `.txt`/`.json` (faster + lower CPU), return via `FileResponse(..., background=BackgroundTask(os.unlink, tmp_path))` so RAM stays flat.
   - Ensure each image's `.txt` caption in the ZIP matches `caption_raw` on disk (or write it from `caption_raw` if missing on disk).
3. **Safe, collision-free, streaming Import:**
   - Stream `UploadFile` in 1 MB chunks to a temp file on disk; validate member count, total uncompressed size cap (e.g. 4 GB), and reject path traversal (`..` / absolute paths).
   - Key extracted images by exact relative/basename filename (not stem alone); if a filename collides with an existing image in the project (or duplicate inside the ZIP), disambiguate cleanly (`<stem>_2<ext>`) and rename its matching `.txt` together.
   - Reuse existing `project["cropped_dir"]` if the project already has cropped images (never orphan existing files); otherwise compute `repeats` from the **actual** imported image count + manifest `training_goal`/`trigger_word`.
   - Always write `<stem>.txt` to `subset_dir` whenever `caption_raw` is non-empty. If importing a manifest-less Kohya ZIP, populate `caption_tags` cleanly from comma-separated tags when `tags_only_captions` or tag-style caption is detected.
   - Verify `image_sha256` and `caption_sha256` against `dataset_manifest.json` on import and return `verified: true/false` + `dataset_sha256` in the API response.
   - Add an import option `apply_project_settings: bool = True` (default `true` when importing into an empty project, optional checkbox when appending to an existing project) to restore `trigger_word`, `model_family`, `training_goal`, `focus_note`, `target_width/height`, `keep_full_resolution`, `use_pony_score_tags`, `tags_only_captions`, `training_overrides`, and `sample_prompts`.
4. **Frontend sync (`app/static/app.js`):**
   - Return full updated `project` from `POST /api/projects/{slug}/import-zip` and refresh Step 1 fields, `state.project.cropped_dir`, Step 2 gallery/cropper, Step 3 captions, and Step 4 training plan.
   - Guard `#downloadDatasetZipBtn` click when no cropped images exist (show toast instead of navigating to raw 400 JSON).

---

### A.3 Export to Pod / Local Pod Snapshots (`/workspace/plinth/datasets/`)

To make side-by-side A/B runs (Kohya vs. Plinth Native, or hyperparameter sweeps on identical data) instantaneous without downloading/re-uploading multi-hundred-MB ZIPs:

- **Storage path:** Add `"datasets": root / "plinth" / "datasets"` to `get_paths()` in `app/config.py` and `mkdir -p /workspace/plinth/datasets` in `runpod/start.sh`.
- **Snapshot layout:**
  ```
  /workspace/plinth/datasets/<snapshot_slug>/
  ├── dataset_manifest.json      # same plinth-dataset-v2 schema with per-file SHA-256 + dataset_sha256
  └── dataset/
      ├── 001.png
      ├── 001.txt
      └── ...
  ```
- **Fast local copy:** Use hardlinks (`os.link`) when on the same filesystem with automatic fallback to `shutil.copy2`, written into a staging directory `.<snapshot_slug>.tmp` and atomically renamed into place so partial snapshots never appear.
- **API routes (in `app/main.py` or new `app/routes_datasets.py`):**
  - `GET /api/datasets/pod` — List saved pod snapshots (name, created_at, image_count, captions_count, trigger_word, training_goal, model_family, total_size_mb, `dataset_sha256`, thumbnail preview URL).
  - `POST /api/projects/{slug}/export-pod` — Save current project's cropped dataset + captions + settings as a named pod snapshot (`{ "snapshot_name": "...", "overwrite": false }`).
  - `POST /api/datasets/pod/{snapshot_slug}/clone-project` — **One-click "Pull into New Project / Clone for Tuning Run"**: creates a brand-new project (e.g. `<base>-native-ab` or user-chosen name), copies/hardlinks the exact images + `.txt` captions into its `raw/` and `img/<repeats>_<trigger>/`, restores all project settings, verifies `dataset_sha256`, and returns the ready-to-train project in <1 second.
  - `POST /api/projects/{slug}/import-pod/{snapshot_slug}` — Pull a pod snapshot into an existing project (same collision-safe logic as ZIP import).
  - `DELETE /api/datasets/pod/{snapshot_slug}` — Delete an old pod snapshot.
- **UI touchpoints:**
  - Step 2 & Step 4 header bar: **"Save to Pod"** button beside **"Download Dataset ZIP"**.
  - Step 2 upload bar / Step 1 project switcher: **"Load from Pod"** modal/drawer listing saved pod snapshots with image count, goal badge, SHA-256 short hash (e.g. `sha256:9f3a2c1e` so Michael can visually confirm two runs have bit-for-bit identical data), and one-click **"Clone as New Run"** or **"Import Here"**.

---

### A.4 Finished LoRA Download Polish

- Keep `GET /api/projects/{slug}/epochs/{filename}` streaming via `FileResponse`, hardened to allow only `.safetensors` and `.plinth.json` sidecars.
- Add optional `GET /api/loras/download?path=...` (restricted strictly inside `/workspace/models/loras` and `/workspace/lora/*/output`) so any finished LoRA in the library can also be downloaded from the Models tab.
- Update `app/static/app.js:1820-1840` and `app/static/index.html:971-975`:
  - Replace stale `"Train, Test in Forge Neo & Download"`, `"Linked to Forge Neo"`, and `"Copy Forge Prompt"` with `"Train, Evaluate & Download"`, `"Ready in Generate & Eval Lab"`, and `"Copy LoRA Prompt"` (and remove the dead `#openForgeBtn`).
  - Add `download` attribute on the **Download LoRA** link and a secondary button to download the training config/metadata sidecar if present.

---

## Phase B — Merge Page Goal Presets (Checkpoint Merge & LoRA Bake-in)

### B.1 Current Merge Architecture (from Audit)

- `app/services/merge_catalog.py` defines:
  - `SDXL_BLOCKS` (20 blocks):
    - `composition`: `BASE`, `IN00`, `IN01`, `IN02`
    - `anatomy`: `IN03`, `IN04`, `IN05`, `IN06`
    - `faces`: `IN07`, `IN08`, `MID`, `OUT00`, `OUT01`
    - `style`: `OUT02`, `OUT03`, `OUT04`, `OUT05`
    - `lighting`: `OUT06`, `OUT07`, `OUT08`
  - `EASY_GROUPS` (5 semantic groups above) + separate `text_encoder_weight`.
  - `resolve_block_weights()` supports `slider_mode` in `"global" | "easy" | "blocks"`, automatically falling back to `"global"` for `is_sd15=True`.
- `app/static/merge.js` mounts the shared slider widget twice: `#ckptSliderHost` (Checkpoint Merge) and `#bakeSliderHost` (LoRA Bake-in), exposing `setValues({ slider_mode, easy_weights, block_weights, text_encoder_weight })` and `setArchitecture(arch)`.
- User-saved JSON presets live in `/workspace/plinth/presets/` via `/api/merge/presets`.

### B.2 Built-In Goal Presets (Single Source of Truth in `merge_catalog.py`)

Add `GOAL_PRESETS: list[dict[str, Any]]` to `app/services/merge_catalog.py` and expose it in `get_catalog_payload()["goal_presets"]`. Each preset defines **both** `easy_weights` (5 semantic groups) and fine-tuned `block_weights` (all 20 SDXL/Pony blocks) plus `text_encoder_weight` and a plain-English description.

#### Weight Mappings (normalized 0.0–1.0 scale; for Checkpoint Merge applied directly, for LoRA Bake-in scaled by the user's Bake Strength slider)

| Goal Preset | Target Concept | `TE` | Composition (`BASE, IN00–02`) | Anatomy (`IN03–06`) | Faces & Identity (`IN07–08, MID, OUT00–01`) | Style & Texture (`OUT02–05`) | Lighting & Micro-Detail (`OUT06–08`) |
|---|---|---|---|---|---|---|---|
| **Person / Likeness** | Lock in facial identity & expression while keeping outfits, poses & scenes flexible | **0.45** | `0.10, 0.10, 0.15, 0.20` (Easy: `0.15`) | `0.30, 0.35, 0.35, 0.45` (Easy: `0.35`) | `0.85, 0.95, 1.00, 1.00, 0.90` (Easy: `0.95`) | `0.35, 0.30, 0.25, 0.25` (Easy: `0.30`) | `0.20, 0.25, 0.20` (Easy: `0.20`) |
| **Skin & Eye Details** | High-frequency pores, iris detail, hair & crisp finish without bleeding faces or composition | **0.10** | `0.00, 0.00, 0.00, 0.05` (Easy: `0.00`) | `0.05, 0.05, 0.10, 0.10` (Easy: `0.10`) | `0.15, 0.20, 0.20, 0.30, 0.45` (Easy: `0.25`) | `0.55, 0.65, 0.80, 0.90` (Easy: `0.75`) | `0.95, 1.00, 1.00` (Easy: `1.00`) |
| **Pose & Action / Composition** | Posture, framing, limbs & spatial layout without memorizing faces or surface style | **0.35** | `0.75, 0.85, 0.90, 0.95` (Easy: `0.85`) | `1.00, 1.00, 1.00, 0.95` (Easy: `1.00`) | `0.55, 0.40, 0.45, 0.35, 0.25` (Easy: `0.40`) | `0.15, 0.15, 0.10, 0.10` (Easy: `0.15`) | `0.10, 0.10, 0.10` (Easy: `0.10`) |
| **Style & Lighting** | Aesthetic, brushwork, color grading & photographic lighting without overriding subject identity | **0.30** | `0.20, 0.20, 0.25, 0.25` (Easy: `0.20`) | `0.15, 0.15, 0.20, 0.20` (Easy: `0.20`) | `0.20, 0.20, 0.25, 0.35, 0.45` (Easy: `0.30`) | `0.85, 0.95, 1.00, 1.00` (Easy: `0.95`) | `1.00, 1.00, 0.95` (Easy: `1.00`) |
| **Balanced (Full)** | Even full-model blend / standard full LoRA bake-in | **0.50** (Ckpt) / **1.00** (Bake) | All `0.50` / `1.00` | All `0.50` / `1.00` | All `0.50` / `1.00` | All `0.50` / `1.00` | All `0.50` / `1.00` |

### B.3 UI & Interaction Behavior

- **Compact Preset Pill Bar** rendered directly inside the shared slider widget (`createSliderWidget` in `app/static/merge.js`), so it appears automatically on **both Checkpoint Merge (`#ckptSliderHost`) and LoRA Bake-in (`#bakeSliderHost`)**.
- Clicking a Goal Preset pill:
  1. Populates **both** `widgetState.easyWeights` and `widgetState.blockWeights` plus `widgetState.teWeight`.
  2. If the user is currently in `global` mode, switches cleanly to `blocks` (or `easy` if they prefer—defaulting to `blocks` so the per-block curve is preserved exactly, while keeping `easy` sliders synced if they switch tabs).
  3. **Remains 100% editable** immediately after clicking—moving any slider clears the active pill highlight (showing "Custom") without losing values.
  4. For **LoRA Bake-in**, preset block values represent relative multipliers `0.0–1.0` (or scaled by the Bake Strength slider if the user clicks a preset while Strength != 1.0, clearly indicated in a tooltip).
- **SD 1.5 behavior:** When `widgetState.isSd15 === true`, the Goal Preset pills are hidden/disabled with the existing notice (*"SD 1.5 uses global weight only — block-level goal presets require an SDXL/Pony checkpoint"*).
- **Coexistence with user presets:** Built-in Goal Presets never clutter or overwrite user-saved JSON presets in `/workspace/plinth/presets/`; users can tweak a Goal Preset and click **Save Preset** to store their own variant.

---

## Phase C — Native Plinth Training Engine (Side-by-Side with Kohya)

### C.1 High-Level Architecture

Mirrors the proven `native_engine.py` + `native_worker.py` subprocess architecture:

```
Plinth Web Process (.venv, no torch)
 ├── app/main.py  (/api/projects/{slug}/training/*)
 ├── app/services/training_plan.py        (shared plan math + Goal Routine Timelines)
 ├── app/services/trainer.py              (existing Kohya runner — untouched during A/B)
 ├── app/services/native_trainer.py       (NEW: manages native_train_worker subprocess, JSON telemetry, Stop Early, Resume)
 └── app/services/gpu_coordinator.py      (unloads Plinth Native inference → 0 MB VRAM before training starts)
          │
          ▼ spawn subprocess in GPU Python venv (/venv/bin/python or /venvs/kohya_ss/bin/python)
            with PYTHONPATH=/workspace/plinth/native_extras
     app/services/native_train_worker.py  (NEW: PyTorch + diffusers SDXL/Pony LoRA trainer)
          ├── Phase 1: Dataset loader + snap_to_64 aspect-ratio bucketing
          ├── Phase 2: Latent & Text-Encoder pre-caching (disk cache keyed by dataset_sha256 + model_hash)
          ├── Phase 3: Native LoRA injection (Kohya-compatible keys + block-targeted mask via merge_catalog.classify_sdxl_key)
          ├── Phase 4: Multi-stage training loop (Goal Timeline scheduler, bf16, grad checkpointing, Min-SNR, noise offset)
          ├── Phase 5: Per-epoch Kohya-compatible .safetensors export + symlink to /workspace/models/loras/<slug>/
          └── Phase 6: Optional Native Per-Epoch Preview rendering (reusing Plinth Native's scheduler/Hires Fix settings)
```

- **Training Engine Toggle:** Add `training_engine: Literal["kohya", "native"] = "kohya"` to `ProjectSetupRequest` / `StartTrainingRequest` / `project.json`, surfaced as a clean segmented toggle (**`Kohya` | `Plinth Native`**) at the top of Step 4.
- **GPU Coordinator Integration:** Update `gpu_coordinator.register_live_checker("training", ...)` in `app/main.py` to check `bool(training_runner.list_active() or native_trainer.list_active())`, and update `gpu_coordinator.py`'s busy message from hardcoded `"Kohya training"` to `"LoRA training"`.
- **Single-project / single-GPU safety:** Only one training run (Kohya or Native) can hold the GPU at a time.

---

### C.2 Core SDXL / Pony Training Pipeline (`native_train_worker.py`)

1. **Single-file `.safetensors` checkpoint loading:**
   - Load UNet, VAE, CLIP-L (`text_encoder`), CLIP-G (`text_encoder_2`), and tokenizers directly from the single-file SDXL/Pony `.safetensors` using `StableDiffusionXLPipeline.from_single_file(..., torch_dtype=torch.bfloat16)` (same battle-tested pattern as `native_worker.py`), with optional external VAE override (`sdxl_vae.safetensors` or custom VAE).
   - Enable `unet.enable_gradient_checkpointing()` and SDPA / xFormers attention for lean VRAM on L40S (easily fits batch size 2–4 at 832×1152 / 1024×1024 in `bf16`).
   - Support both `epsilon` (standard SDXL/Pony) and `v_prediction` (auto-detected from checkpoint metadata or user override) + optional Zero-Terminal SNR.

2. **Dataset-Hash Latent & Text-Encoder Pre-Caching (Huge Speedup for Tuning Runs):**
   - Cache directory: `/workspace/plinth/cache/train_cache/<cache_key>/` where `cache_key = sha256(dataset_sha256 + vae_id + resolution_buckets)`.
   - **Pass 1 (VAE Latents):** Encode every cropped image into its `snap_to_64` bucket latent tensor (`bf16`), storing `original_size`, `crop_coords_top_left`, and `target_size` micro-conditioning alongside each latent. **Unload VAE to CPU/free VRAM immediately after caching.**
   - **Pass 2 (Text Embeddings — when TE LR == 0 or TE is frozen):** Pre-compute CLIP-L + CLIP-G hidden states and pooled embeddings (including long-prompt 75-token chunking + `clip_skip=2` for Pony). **Unload text encoders to free ~2 GB VRAM.** When TE training is active (e.g. early epochs of Person/Likeness), keep TE1/TE2 on GPU in `bf16` with gradient checkpointing, then optionally cache & unload TE the moment the Goal Timeline freezes TE!
   - **Repeat-run payoff:** When Michael runs 3–4 tuning runs on the same pod snapshot dataset (tweaking LR, rank, or block weights), latent caching is a **100% cache hit** — training jumps straight into Epoch 1 Step 1 in ~2 seconds.

3. **Aspect-Ratio Bucketing (`snap_to_64`) & SDXL Micro-Conditioning:**
   - Reuse `snap_to_64()` from `app/services/imaging.py`.
   - Group images into resolution buckets (respecting `keep_full_resolution` by fitting into area ≈ `target_width * target_height` while snapping to 64 px).
   - Compute exact SDXL `add_time_ids = [orig_h, orig_w, crop_top, crop_left, target_h, target_w]` per sample so aspect ratios and framing stay sharp with zero distortion.
   - Sample batches strictly within a bucket, shuffling bucket order and intra-bucket order every epoch with a deterministic seed for reproducible A/B comparisons.

4. **Native LoRA Injection & Kohya-Compatible `.safetensors` Export:**
   - Implement clean-room `LoRALinear` and optional `LoRAConv2d` (LoCon) + optional DoRA magnitude vector wrappers in PyTorch (zero dependency on `peft` version quirks, full control over per-block LR multipliers and freeze/unfreeze mid-run).
   - Inject into UNet attention projections (`to_q, to_k, to_v, to_out.0`), feed-forward linear layers (`ff.net.*`), and optionally `Conv2d` layers when `use_locon=True`; plus CLIP-L and CLIP-G attention/MLP projections when TE training is enabled.
   - **Export strictly in Kohya `.safetensors` key format:**
     - `lora_unet_<kohya_module_path>.lora_down.weight`
     - `lora_unet_<kohya_module_path>.lora_up.weight`
     - `lora_unet_<kohya_module_path>.alpha` (scalar tensor)
     - `lora_te1_<...>` and `lora_te2_<...>`
     - Standard `ss_*` metadata header (`ss_network_dim`, `ss_network_alpha`, `ss_base_model_version`, `ss_learning_rate`, `ss_epoch`, `plinth_goal_routine`, `plinth_dataset_sha256`).
   - Result: every LoRA trained by Plinth Native loads seamlessly in **Plinth Native Generate, Eval Lab, Merge Bake-in, ComfyUI, Forge, and CivitAI**.
   - Atomic save to `.<name>.safetensors.part` → rename to `<slug>-000001.safetensors` → symlink into `/workspace/models/loras/<slug>/`.

5. **Optimizers, Schedulers, Loss & Regularization:**
   - **Optimizers:** `AdamW8bit` (default via `bitsandbytes`, already installed in Kohya venv), `Adafactor` (memory-light, great for higher ranks), `AdamW` (standard PyTorch fallback), and `Prodigy` (auto-detected if `prodigyopt` is installed in `native_extras`, with clear UI badge).
   - **LR Schedulers:** `cosine`, `cosine_with_restarts`, `constant_with_warmup`. Separate parameter groups for UNet (per-block LR scaling!) and Text Encoders.
   - **Loss & Noise:**
     - MSE or Huber loss (`huber` reduces outlier spike overbaking on small datasets).
     - Min-SNR Gamma weighting (default `5.0`).
     - Noise offset (e.g. `0.03–0.05` for richer darks/lighting when desired) + optional multi-res noise.
   - **Caption Augmentation:**
     - `keep_tokens` (protects trigger word at the start of the prompt).
     - Tag shuffling (shuffles comma-separated tags after `keep_tokens` every step so the model never memorizes tag order).
     - Caption dropout (`caption_dropout_rate`) and per-tag dropout (drops random non-trigger tags with probability `p`, hugely improving likeness flexibility!).
   - **Stop Early & Resume:**
     - On `Stop Early`, send a graceful `SIGUSR1` (or stdin JSON `{"cmd": "stop_save"}`) to `native_train_worker.py`. The worker finishes the current step, **saves a clean partial/interrupted LoRA checkpoint** (e.g. `<slug>-step0420.safetensors`) plus optional optimizer state, and exits cleanly with 0 MB VRAM held.
     - **Resume from Checkpoint:** Save lightweight training state (`resume_state.pt`: LoRA weights, optimizer, scheduler, RNG state, epoch/step) on request so a run can be extended (e.g. epochs 11–16) without restarting from scratch.

---

### C.3 Goal-Specialized Training Routines & Multi-Stage Timelines

This is the biggest quality advantage over vanilla Kohya. Instead of one flat config across all epochs and all UNet blocks, Plinth Native lets each `TrainingGoal` drive a **declarative multi-stage timeline** (inspectable and overridable in the Advanced Drawer):

1. **`person` — Person / Likeness (High Likeness + Prompt Flexibility)**
   - **Block LR Multipliers** (via `merge_catalog.classify_sdxl_key`):
     - `IN07–IN08, MID, OUT00–OUT01` (Faces & Identity): **1.0×**
     - `IN03–IN06` (Anatomy/Structure): **0.55×**
     - `OUT02–OUT05` (Style/Texture): **0.45×**
     - `OUT06–OUT08` (Lighting/Micro-detail): **0.50×**
     - `BASE, IN00–IN02` (Composition/Framing): **0.25×** (prevents memorizing dataset crops/backgrounds!)
   - **Multi-Stage Timeline:**
     - **Stage 1 — Identity Anchor (Epochs 1–3):** Train UNet + gentle Text Encoder (`TE LR = 0.25 × UNet LR`), moderate tag shuffle + light tag dropout (`0.10`) so the trigger token binds cleanly to facial identity.
     - **Stage 2 — Likeness Refinement & Flexibility (Epochs 4–8):** **Freeze Text Encoders** (prevents prompt bleed and keeps base model vocabulary intact!), boost per-tag dropout (`0.20`) and caption dropout (`0.05`), cosine decay on UNet identity blocks.
     - **Stage 3 — Detail Polish (Final 20% epochs):** Gentle LR tail with slight weight shift toward `OUT01, OUT06–08` to crisp up eyes/skin without overcooking.
   - **Roadmap (Phase C2+):** Optional face/subject-region weighted loss mask (auto-detected bounding box or user mask weighting the subject 1.5× over background pixels).

2. **`detail` — Skin & Eye Details (Texture Isolation without Face Bleed)**
   - **Block LR Multipliers:**
     - `OUT05–OUT08` (Fine texture & micro-detail): **1.0×**
     - `OUT02–OUT04` (Surface rendering): **0.75×**
     - `OUT00–OUT01` (Facial micro-structure): **0.45×**
     - `IN07–IN08, MID` (Identity): **0.15×** (explicitly suppresses copying individual faces!)
     - `BASE, IN00–IN06` (Composition/Anatomy): **0.05–0.15×**
   - **Timestep Weighting:** Bias sampled diffusion timesteps toward **lower/mid noise (`t ∈ [0, 550]`)** where SDXL resolves pores, iris fibers, eyelashes, and hair strands rather than global composition.
   - **Timeline:** Text Encoders frozen (or very low LR in Epoch 1 only), lower network rank (`dim=16, alpha=8`), Huber loss to avoid grainy over-sharpening.

3. **`pose` — Pose & Action (Structure & Framing without Subject Lock)**
   - **Block LR Multipliers:**
     - `IN03–IN06` (Anatomy & Pose geometry): **1.0×**
     - `BASE, IN00–IN02` (Framing & Composition): **0.85×**
     - `IN07–IN08, MID` (Global coherence): **0.60×**
     - `OUT00–OUT08` (Face/Style/Lighting): **0.20–0.30×**
   - **Timestep Weighting:** Bias toward **mid/high noise (`t ∈ [350, 999]`)** where SDXL establishes body posture, limb placement, and camera angle.
   - **Timeline:** Higher tag shuffle + aggressive non-pose tag retention so people/clothing stay decoupled from the pose trigger.

4. **`style` — Style & Lighting (Transferable Aesthetic)**
   - **Block LR Multipliers:**
     - `OUT02–OUT08` (Style, texture, lighting, color grading): **1.0×**
     - `IN07–IN08, MID, OUT00–OUT01`: **0.35×**
     - `BASE, IN00–IN06`: **0.20×**
   - **Timeline:** Gentle TE across early half of epochs, higher caption dropout (`0.10–0.15`) so the aesthetic activates even on sparse prompts, slight noise offset (`0.03`) for deep shadows/highlights.

5. **`standard` — Full Uniform (Kohya-Parity Baseline)**
   - All 20 blocks at `1.0×`, uniform timestep sampling, single-stage schedule. **Essential for clean A/B benchmarking against Kohya** before enabling goal-specialized timelines.

---

### C.4 Per-Epoch Native Previews & Eval Lab Integration

- Instead of Kohya's rigid Euler-a sample runner, `native_train_worker.py` can render per-epoch preview prompts **in-process** right after saving each epoch (temporarily loading the VAE back or running a tiny inference pass with the active LoRA weights already in VRAM, then offloading VAE again).
- Supports Michael's exact Generate defaults (832×1152 portrait, chosen scheduler, CFG, optional Hires Fix with Upscaler = `None`, fixed seed per prompt card so every epoch is directly comparable).
- Saved previews drop into `dirs["samples"]` (same `/api/projects/{slug}/samples/{filename}` route) and saved LoRA epochs auto-link into `/workspace/models/loras/<slug>/`.
- **Eval Lab Shortcut:** Add a one-click **"Open in Eval Lab (Epoch × Weight Grid)"** button on the Step 4 finished epochs card that pre-populates Eval Lab with all saved epochs from the run and the project's trigger prompt.

---

### C.5 Structured Live Telemetry (No More Regex Scraping)

`native_train_worker.py` emits single-line JSON events prefixed with `PLINTH_EVENT:` on stdout (while keeping human-readable logs for the log drawer):

```json
{"event": "cache", "phase": "latents", "done": 24, "total": 32, "cache_hit": false}
{"event": "step", "step": 140, "total_steps": 1200, "epoch": 2, "total_epochs": 10, "stage": "Identity Anchor", "loss": 0.0842, "ema_loss": 0.0911, "grad_norm": 0.42, "unet_lr": 0.0001, "te_lr": 0.000025, "vram_gb": 19.4, "step_ms": 310, "eta_sec": 328}
{"event": "epoch_saved", "epoch": 2, "filename": "myproj-000002.safetensors", "size_mb": 144.2}
{"event": "sample_saved", "epoch": 2, "filename": "myproj_e02_p01.png"}
```

`native_trainer.py` parses these into `get_status(slug)` with the same top-level fields as `TrainingRunner.get_status()` plus `engine`, `ema_loss`, `grad_norm`, `vram_gb`, `eta_sec`, `stage`, and `loss_history[]` (enabling a clean live SVG loss sparkline in Step 4).

---

## Phase D — Side-by-Side A/B Verification & Kohya Sunset Criteria

Before ever considering removing Kohya:

1. **Snapshot a real dataset** with Phase A's **Save to Pod** (`/workspace/plinth/datasets/<name>`, record its `dataset_sha256`).
2. **Clone twice** using **Clone as New Run**:
   - Run 1: `<name>-kohya` — Engine = **Kohya**
   - Run 2: `<name>-native-baseline` — Engine = **Plinth Native** (`standard` uniform routine, matching dim/alpha/LR/epochs/steps)
   - Run 3: `<name>-native-goal` — Engine = **Plinth Native** (Goal Timeline, e.g. `Person / Likeness`)
3. **Evaluate blindly in Eval Lab** using identical seeds, prompts (close-up portrait, full-body different outfit, side profile, different lighting), and Epoch × Weight Grids (`0.6, 0.8, 1.0`).
4. **Kohya Sunset Criteria (all must pass on real L40S runs):**
   - Bit-for-bit compatible `.safetensors` load cleanly in Plinth Native, Merge Bake-in, and external tools.
   - Native Baseline matches Kohya likeness/sharpness and runs at least as fast (faster on repeat runs via latent cache).
   - Native Goal Routine visibly improves likeness + prompt flexibility (less outfit/background bleed) over Kohya.
   - Stop Early saves a valid usable checkpoint and releases VRAM to 0 MB.
   - Zero OOMs across 10–80 image datasets on L40S.
   - Only after Michael signs off on A/B results do we optionally remove Kohya from `runpod/start.sh` and switch to a clean, fast PyTorch/CUDA base image with a single unified venv.

---

---

## Phase E — Model-Based Photo Upscaler & Face-Preserving Restore

### Goal
Add a dedicated **Photo Upscaler** inside Plinth that uses the currently loaded SDXL/Pony checkpoint to upscale and restore **real, low-quality photos** (non-AI photography)—adding natural skin pores, eye detail, hair strands, and fabric texture **without altering facial identity, expression, or composition**.

### Architecture (Reusing `native_worker.py` + `spandrel`)
1. **Optional Pre-Clean Pass (`spandrel`):**
   - For heavily compressed (JPEG artifacts) or tiny source photos, optionally run a lightweight real-photo upscaler model from `/workspace/models/upscalers` (e.g., `RealESRGAN_x4plus`, `4x_NMKD-Superscale`, or `4x-UltraSharp`, already supported via `spandrel`) or Lanczos resize to target dimensions before diffusion, preventing compression blocks from being amplified into fake skin texture.
2. **Tiled Low-Denoise img2img (`native_worker.py` command `upscale_photo`):**
   - Slices the resized image into overlapping tiles (`1024×1024` with `128 px` feather/cosine-blended overlap) so photos can be upscaled cleanly to `2×`–`4×` (up to 4K) on an L40S without OOMing or visible seams.
   - Runs each tile through the active SDXL/Pony checkpoint at **low denoising strength (`0.15–0.28`, default `0.22`)** and **low CFG (`3.0–4.0`, default `3.5`)** using Plinth Native's `fp32` VAE decode (`force_upcast=True`) and `Automatic` scheduler.
   - Uses a neutral photographic restoration prompt by default (e.g., natural film/camera texture, zero stylization) with an optional override or quick auto-caption hint.
3. **SDXL ControlNet Tile Conditioning (Identity & Geometry Lock):**
   - Plain img2img alone—even at low denoise—can subtly shift eyes, nose bridge, or teeth on blurry real photos.
   - Support an optional **SDXL ControlNet Tile** model stored in `/workspace/models/controlnet/` (e.g., `xinsir/controlnet-tile-sdxl-1.0`, ~2.5 GB, downloadable from the Models tab or on first use) applied per tile with adjustable **Structure Lock strength (`0.0–1.0`, default `0.85`)**.
   - Gracefully falls back to pure tiled low-denoise img2img if no ControlNet Tile weights are installed, with a clear UI badge showing whether ControlNet Tile lock is active.
4. **UI Surface & LoRA Dataset Integration:**
   - **Standalone Upscaler Tool** (sub-view under **Generate** or compact **Upscale** tab): drag-and-drop photo uploader, Scale (`1.5×`, `2×`, `3×`, `4×`), Detail / Denoise slider (`0.10–0.35`), Structure Lock (ControlNet Tile strength), optional Pre-Clean upscaler selector, interactive **Before / After split slider**, and one-click Download / Save to Gallery.
   - **Dataset Prep Hook (LoRA Trainer Step 2):** Add an optional **"Restore / Upscale Low-Res Photo"** action on uploaded dataset images so Michael can sharpen blurry real reference photos before cropping and captioning.

## Suggested Build Order, File Manifest & Test Plan

| Phase | Scope | Files to Create / Modify | Automated Tests |
|---|---|---|---|
| **Phase A** | Export/Import v2 fixes, Export-to-Pod snapshots, LoRA download polish & stale Forge wording cleanup | **Modify:** `app/config.py`, `app/services/imaging.py`, `app/main.py`, `app/static/app.js`, `app/static/index.html`, `runpod/start.sh`<br>**Create:** `app/services/pod_datasets.py` | **Create:** `tests/test_dataset_portability.py` — round-trip ZIP v2 SHA-256 bit-for-bit test, stale-file exclusion, collision disambiguation, manifest restore, missing-`.txt` writeback, pod snapshot save/clone/delete, epoch download hardening |
| **Phase B** | Merge Page Goal Presets (5 presets) on Checkpoint Merge & LoRA Bake-in | **Modify:** `app/services/merge_catalog.py`, `app/static/merge.js`, `app/static/styles.css` | **Create/Extend:** `tests/test_merge_phase1.py` — verify all 5 `GOAL_PRESETS` have all 20 `SDXL_BLOCK_IDS` + 5 `EASY_GROUPS` + `text_encoder_weight`, catalog payload exposure, SD 1.5 fallback |
| **Phase C1** | Native Trainer core loop + Engine toggle (`Kohya` | `Plinth Native`) + latent cache + Kohya-compatible export + Stop Early + JSON telemetry | **Create:** `app/services/native_train_worker.py`, `app/services/native_trainer.py`<br>**Modify:** `app/models.py`, `app/main.py`, `app/services/gpu_coordinator.py`, `app/static/index.html`, `app/static/app.js` | **Create:** `tests/test_native_trainer_core.py` — dry-run, LoRA key naming parity with Kohya, `snap_to_64` bucketing & micro-conditioning math, cache key determinism, JSON telemetry parser, GPU coordinator handoff, mock-worker end-to-end status & Stop Early |
| **Phase C2** | Goal-Specialized Training Routines & Multi-Stage Timelines + Native Per-Epoch Previews + Eval Lab shortcut + Loss sparkline | **Modify:** `app/services/training_plan.py`, `app/services/native_train_worker.py`, `app/services/native_trainer.py`, `app/static/index.html`, `app/static/app.js`, `app/static/styles.css` | **Create:** `tests/test_goal_timelines.py` — block LR multiplier assignment via `classify_sdxl_key`, stage transitions (TE freeze at boundary epoch), timestep weighting distributions for `detail` vs `pose`, Eval Lab handoff |
| **Phase D** | L40S A/B verification runs & optional Kohya removal / clean PyTorch base image | **Optional later:** `runpod/start.sh`, `README.md` (only after Michael approves A/B results) | Real GPU A/B Eval Lab grids + full pytest suite + headless Chrome UI check |
| **Phase E** | Model-based Photo Upscaler (tiled low-denoise img2img + SDXL ControlNet Tile lock + Before/After slider + Trainer dataset hook) | **Modify:** `app/config.py`, `app/services/native_worker.py`, `app/services/native_engine.py`, `app/routes_native.py`, `app/static/index.html`, `app/static/native.js`, `app/static/app.js`, `runpod/start.sh` | **Create:** `tests/test_photo_upscaler.py` — tile grid & cosine overlap blending math, ControlNet Tile presence/fallback detection, `/api/native/upscale-photo` route & parameter bounds, Before/After UI wiring |

---

## Open Questions / Confirmations Before Starting Phase A

1. **Build order:** Start with **Phase A (Export/Import fixes + Export to Pod)** and **Phase B (Merge Goal Presets)** first so you have rock-solid dataset snapshots and Merge presets ready immediately, then roll into **Phase C1/C2 (Native Trainer)**?
2. **Pod snapshot storage:** Is `/workspace/plinth/datasets/` good for saved pod snapshots (persists on RunPod network/volume storage alongside `/workspace/plinth/presets` and `/workspace/plinth/gallery`)?
3. **Default engine during A/B:** Keep `Kohya` as the default toggle selection during Phase C1 until you've verified your first side-by-side A/B run on the L40S, then flip the default to `Plinth Native` once you're happy with the results?
