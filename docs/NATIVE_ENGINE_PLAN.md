# Plinth Native Engine Plan — Merge & LoRA Tools, CivitAI Browser, Native Generation

Status: **Revised after review — decisions locked in §7** (planning only — no application code changed)
Repo: `https://github.com/GBMe-Build/plinth` · local checkout `/workspace/sdxl-lora-studio` @ `80e107f`
Target runtime: RunPod pod, image `ghcr.io/ashleykleynhans/kohya:cu128-py311-28.1.0`

> **Licensing note.** NeoMerger (AkiumAI) is licensed **CC BY-NC 4.0**. Plinth uses it only as a
> *feature reference* (which tools exist, which edge cases occur in the wild). All Plinth merge
> code must be a **clean-room implementation** of published algorithms (SLERP, TIES, DARE,
> Task Arithmetic, Breadcrumbs, DELLA, NuSLERP, Model Stock, SVD LoRA extraction). Do not copy
> NeoMerger source, its Easy-mode weight tables, its UI text, or its metadata key names.

---

## 0. What was inspected (read-only)

| Area | Findings that shape the plan |
| --- | --- |
| `app/main.py` (1,696 lines) | Single FastAPI module. Routes: health, session Civitai key, `/api/models`, downloads, projects/crop/captions/training, `/api/forge/*` proxy (txt2img, hires-fix, img2img, progress, interrupt, png-info), gallery serving. |
| Plinth venv (`.venv`, Python 3.13 via uv) | `requirements.txt` = fastapi, uvicorn, python-multipart, pydantic, httpx, Pillow, pytest. **No torch, no safetensors, no numpy.** Heavy ML work already runs in other processes (JoyCaption and Kohya in the Kohya venv). |
| `app/services/downloader.py` | Threaded `DownloadManager`, httpx streaming, `civitai.com` → `civitai.red` fallback, Bearer key from in-memory `SessionSecrets`, hidden `.<name>.<jobid>.part` then `Path.replace`. Always requires an API key. Only uses Content-Disposition when the default name is `civitai_model_*`. No disk-space check, no resume, no hash check, no size check. Only writes to `checkpoints/`. |
| `app/services/checkpoint_sanitizer.py` | Header-only safetensors reader (no torch). Knows about `.wrapped.` token-embedding keys and stray HuggingFace-style TE2 (`conditioner.embedders.1.model...`) duplicates. Writes a streamed copy into `<checkpoints>/.kohya_cache/`. **Must be reused / extended, not duplicated.** |
| `app/services/captions.py` / `trainer.py` | JoyCaption runs in a subprocess with the Kohya Python (`/venv/bin/python` or `/venvs/kohya_ss/bin/python`) and exits to free 100 % of VRAM. Kohya runs via `accelerate launch` in its own process group; stop = SIGTERM → SIGKILL. Epochs are symlinked into `/workspace/models/loras/<slug>/`. |
| Generate VAE control | Single VAE dropdown (`genVaeSelect`, from `/api/forge/vaes`), sent as `override_settings.sd_vae`; `hr_additional_modules` is forced to `["Use same choices"]` for Hires Fix. No text-encoder selection exists today. |
| Model folders | `/workspace/models/{checkpoints,loras,vae}` exist; no `text_encoder` folder yet. |
| Gallery | `/workspace/gallery/plinth_<stamp>_<seed>[_hr]_<4hex>.png`, **pruned after 7 days**. Filenames validated by regex. |
| Frontend | `index.html` top-bar nav: **Generate | LoRA Trainer | PNG Info** (+ training indicator pill). `app.js` ≈ 3,600 lines; progress via polling (`pollDownload`, training status polls); UI location persisted in `localStorage`. Generate checkpoint list comes from Forge `/api/forge/sd-models`; trainer checkpoint list from `/api/models`. |
| Design tokens (`styles.css`) | Alabaster Gallery Light: `--bg #F7F6F3`, `--surface #FFFFFF`, `--border #E6E4DD`, `--text #18181B`, `--muted #64748B`, `--primary #2563EB`, `--emerald #10B981`, `--amber #D97706`, `--danger #DC2626`, radius 16/10 px, soft shadow. |
| Tests | 15 pytest files (API/security, sanitizer, frontend JS parse guard, parity fixes, etc.). Frontend guard runs `node --check app/static/app.js`. |
| `runpod/start.sh` | Creates Plinth venv, starts Plinth on 8080, launches `install_forge_neo.sh` in background (Forge Neo on 7860 with symlinked model dirs + CivitAI Browser Neo + NeoMerger extensions). **Clones `GBMe-Build/sdxl-lora-studio`, not `GBMe-Build/plinth`** — decided: switch to `plinth` (D-8). |
| Kohya 28.1.0 pins (from `pyproject.toml` / `uv.lock` of tag `v28.1.0`; image release notes: PyTorch 2.11.0, CUDA 12.8.1) | torch `2.11.0+cu128`, diffusers `0.40.0`, transformers `5.17.0`, accelerate `1.15.0`, safetensors `0.8.0`, huggingface-hub `1.32.0`, numpy `>=1.26,<2` (lock 1.26.4), pillow `>=13`, lycoris-lora `3.2.0.post2`, bitsandbytes `0.50.2`, opencv-python `4.10.0.84`. **Verify on the live pod with `pip freeze` before Phase 3.** |
| NeoMerger 1.5.0 (`/tmp/neomerger.py`) | Edge cases studied: 20-slot SDXL block schema, Kohya LoRA block naming, Easy semantic categories, fp8 scale keys, prefix normalisation, streaming `.part` writer, LoRA/LoKr/DoRA key formats, SVD extraction fallbacks. |

---

## 1. Architecture Overview & Guiding Principles

### 1.1 Principles
1. **Zero regressions.** Generate, LoRA Trainer, PNG Info, cropping, captions, downloads and the Forge proxy keep their current routes and behaviour. New features are *additive* routes and tabs.
2. **Keep Plinth's own venv lightweight.** Plinth's web process never imports torch. All tensor work runs in **worker subprocesses using the Kohya Python** (the same pattern JoyCaption already uses). This avoids installing a second CUDA torch (several GB) into Plinth's venv and avoids version drift.
3. **Never touch Kohya's pins.** No `pip install -U` inside the Kohya venv. Any extra package is installed only if missing, pinned, and checked with `pip check` / `pip freeze` diff before and after.
4. **One shared background-job pattern.** Merge, bake-in, extract, downloads and native generation all use the same job model: `queued → running → (completed | cancelled | error)`, progress 0–100, message, result, error; polled by the UI (Plinth already polls; no SSE needed).
5. **Atomic outputs.** Every model/file write goes to a hidden `.<name>.<jobid>.part` and is renamed into place only after validation. Cancelled/failed jobs never leave half-written models that show up in dropdowns.
6. **Clean-room math, tested against math, not against NeoMerger binaries.** Unit tests assert known algebraic properties (e.g. Weighted Sum at α=0 equals A; α=1 equals B; SLERP endpoints; TIES with one donor equals task arithmetic).
7. **Phased and reversible.** Phase 1 and 2 ship while Forge Neo stays the generator. Phase 3 adds the native engine *behind a toggle* with Forge Neo as fallback.

### 1.2 Process / environment layout

```
Plinth web process  (.venv, py3.13, no torch)
 ├── existing routes (Generate via Forge proxy, Trainer, PNG Info)
 ├── /api/jobs/*            shared JobManager (new, app/services/jobs.py)
 ├── /api/merge/*   ──────► spawn: <kohya python> -m app.workers.merge_worker   (Phase 1, CPU)
 ├── /api/civitai/* ──────► in-process httpx threads (Phase 2, no torch)
 └── /api/native/*  ──────► spawn/keep: <kohya python> -m app.workers.native_engine (Phase 3, GPU)
Forge Neo (forge .venv, py3.13) ── optional fallback generator (Phase 3 toggle)
Kohya training (kohya venv) ── unchanged
JoyCaption (kohya venv subprocess) ── unchanged
```

Workers talk to Plinth over stdout JSON lines (JoyCaption already does this), which keeps progress, logs and errors structured and avoids adding RPC dependencies.

### 1.3 Shared job runner (`app/services/jobs.py`, Phase 1)
- `JobManager.start(kind, payload) -> job_id`, `get(job_id)`, `list(kind=None)`, `cancel(job_id)`.
- Each job: `{job_id, kind, status, percent, message, created_at, finished_at, result, error, log_tail}`.
- Runs the worker subprocess, reads JSON-line events (`progress`, `log`, `done`, `error`), stores state under a lock.
- **Cancel** sets a flag the worker checks between tensors/steps; after a grace period it terminates the process group (same SIGTERM→SIGKILL approach as `trainer.stop_training`), then removes the `.part` file.
- Single **heavy-job lock** (`heavy_job_slot`) so two merges/extracts don't run at once and exhaust RAM; downloads are exempt (network-bound).
- Job state lives in memory; the UI reattaches after tab switches/reloads by listing active jobs (`GET /api/jobs?active=1`), mirroring `/api/training/active`.

### 1.4 Proposed file layout (new files only)
```
app/services/jobs.py                 shared job runner + heavy-job slot
app/services/safetensors_io.py       header reader (reuse sanitizer reader), key normalisation, dtype tags
app/services/model_registry.py       unified local model listing (checkpoints, loras incl. project epochs, vaes, upscalers) + change counter
app/services/merge_recipes.py        request validation, output naming, presets (JSON under /workspace/plinth/merge_presets)
app/workers/__init__.py
app/workers/merge_worker.py          subprocess entry (Kohya python)
app/workers/merge/blocks.py          20-slot block mapping (ckpt + LoRA naming), Easy semantic groups
app/workers/merge/methods.py         WS, SLERP, AddDiff, TrainDiff, TIES, DARE, TA, Breadcrumbs, DELLA, NuSLERP, ModelStock
app/workers/merge/lora_io.py         LoRA/LoKr/DoRA/PEFT parsing, bake-in, LoRA merge, SVD extract
app/workers/merge/stream_writer.py   streaming safetensors writer (.part → rename)
app/workers/merge/inspect.py         header/metadata inspection
app/services/civitai_client.py       Phase 2 API client (search, model, version, by-hash)
app/services/model_downloads.py      Phase 2 general downloader (resume, disk check, hash)
app/workers/native_engine.py         Phase 3 generation worker
app/workers/engine/*.py              pipelines, prompts (Compel), loras, hires, detailer, previews
app/services/gallery_store.py        Phase 3 persistent gallery index
app/static/merge.js / civitai.js / native.js   (or sections in app.js; separate files keep app.js reviewable)
docs/NATIVE_ENGINE_PLAN.md           this document
tests/test_merge_*.py, tests/test_civitai_*.py, tests/test_native_*.py
```

---

## 2. Phase 1 — Native Merge & LoRA Tools tab

### 2.1 Scope
Sub-tabs: **Merge · LoRA Bake-in · LoRA Merge · LoRA Extract · Inspect**, plus a **Save Current Active Model** action on the Merge sub-tab (§2.15).
Supported architectures: **SDXL / Pony** (full Easy + 20-block sliders) and **SD 1.5** (global Alpha only; decided). (Block Probe is *not* in scope; it needs a live in-memory model and belongs with Phase 3, where it can be offered as "preview merge without saving".)

### 2.2 Backend modules
| Module | Responsibility |
| --- | --- |
| `app/services/safetensors_io.py` | Read headers without torch (reuse `checkpoint_sanitizer.read_safetensors_header`); detect architecture (SDXL/Pony vs SD1.5 vs unsupported DiT); list keys, shapes, dtypes; detect fp8 + scale keys; detect quantised formats to refuse. |
| `app/services/merge_recipes.py` | Validate requests (files exist, inside allowed model roots, architecture compatible, method-specific requirements such as Model C), resolve output names, prevent overwriting inputs, estimate output size and free disk. |
| `app/workers/merge_worker.py` | Runs in Kohya Python. Loads lazily (`safetensors.safe_open`), iterates output keys in planned order, merges tensor-by-tensor in fp32, casts to output precision, streams to disk. Emits progress per N tensors. |
| `app/workers/merge/blocks.py` | Map every key to one of 20 slots; Easy groups → 20 weights. |
| `app/workers/merge/methods.py` | Pure tensor functions, fp32 math, deterministic seeds for stochastic methods. |
| `app/workers/merge/lora_io.py` | Parse LoRA formats; compute deltas; bake; merge LoRAs; SVD extract. |
| `app/workers/merge/stream_writer.py` | Header-first streaming writer, `.part`, fsync, size check, atomic rename, abort cleanup. |
| `app/workers/merge/inspect.py` | Architecture, precision, tensor counts, metadata (modelspec, Kohya `ss_*` training info, merge recipes, LoRA rank/alpha/network module), trigger words (`ss_tag_frequency`). |

### 2.3 API endpoints
| Method & path | Purpose |
| --- | --- |
| `GET /api/merge/models` | Local checkpoints, LoRAs (incl. project epoch symlinks, de-duplicated by real path), VAEs, text encoders — from `model_registry`. |
| `GET /api/merge/active-model` | Currently active checkpoint + active VAE / text-encoder overrides, resolved to disk paths (§2.15). |
| `POST /api/merge/save-active` | Preflight (dry-run report) or start a "Save Current Active Model" job (§2.15). |
| `GET /api/merge/methods` | Method list with plain-English card text, required inputs (B, C), options (density, epsilon, gamma…), multi-donor support. Single source of truth for the UI cards. |
| `GET /api/merge/blocks` | 20 block labels + descriptions + Easy group definitions. |
| `POST /api/merge/inspect` | `{path}` → inspection report (header-only, fast; can run in Plinth without torch for headers, metadata parsed as JSON). |
| `POST /api/merge/preflight` | Validate + disk/RAM estimate + compatibility warnings (arch mismatch, precision downgrade, missing keys) without starting. |
| `POST /api/merge/run` | Start checkpoint merge job. |
| `POST /api/merge/bake` | Start LoRA bake-in job (supports `dry_run: true` → match report only). |
| `POST /api/merge/lora-merge` | Start LoRA + LoRA job. |
| `POST /api/merge/extract` | Start LoRA extraction job. |
| `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`, `GET /api/jobs?active=1` | Shared job status / cancel / reattach. |
| `GET/POST/DELETE /api/merge/presets` | Save/load slider + method presets (JSON on disk, no secrets). |
| `POST /api/merge/clear-metadata` | Optional: write a copy without metadata (never in place). |

Path safety: every path must resolve (after following symlinks) inside `/workspace/models/{checkpoints,loras,vae,text_encoder}` or `/workspace/lora/<slug>/output`; reject `..`, absolute paths elsewhere, and non-`.safetensors` inputs in v1 (`.ckpt` pickle loading is refused with a clear message — pickle can execute code).

### 2.4 Merge methods — plain-English cards (shown beside the selector)
| Method | Card text (plain English) | Inputs | Options |
| --- | --- | --- | --- |
| **Weighted Sum** | "The classic blend. Mixes A and B by a ratio. Predictable and smooth; can look slightly soft if the models are very different." | A, B (+ optional extra donors) | α |
| **SLERP** | "Blends along a curve instead of a straight line, which usually keeps contrast and sharpness better than Weighted Sum." | A, B | α |
| **Add Difference** | "Copies what makes B different from C onto A. Use it to move B's style onto A when you know B's original base (C)." | A, B, **C** | α |
| **Train Difference** | "Like Add Difference, but re-scales the change to match how strongly A reacts, so the transferred style lands at a similar strength." | A, B, **C** | α |
| **Task Arithmetic** | "Treats each model as 'base plus a change' and adds those changes together. Good for combining fine-tunes of the same base." | A (base), B… | α per donor |
| **TIES** | "Like Task Arithmetic, but first drops tiny changes and makes the models agree on direction, so details don't cancel out." | A (base), B… | density |
| **DARE** | "Randomly drops most small changes and boosts the rest, which reduces interference when mixing several models." | A (base), B… | density, seed |
| **Breadcrumbs** | "Keeps the middle-sized changes and drops both noise and extreme outliers." | A (base), B… | density, gamma |
| **DELLA** | "Like DARE, but bigger changes are more likely to be kept, which preserves strong features." | A (base), B… | density, epsilon, seed |
| **NuSLERP** | "A SLERP variant that falls back gracefully when two weights point in opposite directions; can work per row of each matrix." | A, B | α, row-wise |
| **Model Stock** | "Averages several fine-tunes of the same base using how similar they are. Ignores the alpha slider." | A (base), ≥2 others | — |

Implementation rules:
- All math in **fp32**, cast to output dtype at write time.
- **Stochastic methods (DARE, DELLA)** take an explicit seed (default fixed) so a merge is reproducible; seed is stored in output metadata.
- **Per-block weights apply to every method**: for interpolation methods the block weight is the interpolation factor for that block; for task-vector methods it scales that block's task vector; Model Stock ignores them (card says so, sliders disabled).
- Alpha meaning is stated on the card (e.g. Weighted Sum α = "how much of B").
- Non-float tensors (e.g. `position_ids`) are copied from A unchanged.

### 2.5 Block model (20 slots)
Slots: `BASE, IN00–IN08, MID, OUT00–OUT08` (indices 0…19).

Checkpoint key → slot (after prefix normalisation, see audit K-1):
- `...input_blocks.{i}.*` → `1 + i` (i = 0..8)
- `...middle_block.*` → 10
- `...output_blocks.{i}.*` → `11 + i` (i = 0..8)
- everything else (`time_embed`, `label_emb`, `out.*` final conv, `conditioner.*` text encoders, `first_stage_model.*` VAE) → **BASE (0)**. **Decided:** text encoders get their **own slider "Text Encoders (TE1 + TE2)"** in both Checkpoint Merge and LoRA Bake-in, defaulting to the BASE value, because identity/style from a LoRA often lives in the TEs and users want to control it separately. VAE keys default to A (or the VAE swap).

Kohya LoRA key → slot (names are diffusers-style):
- `lora_te1_*`, `lora_te2_*`, `lora_te_*` → text-encoder slider (BASE group)
- `lora_unet_down_blocks_{0,1,2}_attentions_{j}` → IN as: (0,0)→IN00, (0,1)→IN01, (1,0)→IN02, (1,1)→IN03, (2,0)→IN04, (2,1)→IN05
- `lora_unet_down_blocks_{0,1,2}` resnets/downsamplers → nearest: down 0 → IN00, down 1 → IN02, down 2 → IN04 (documented approximation; shown in the bake report)
- `lora_unet_mid_block` → MID
- `lora_unet_up_blocks_{0,1,2}_attentions_{0,1,2}` → OUT00..OUT08 in order
- `lora_unet_up_blocks_{n}` resnets/upsamples → first attention slot of that up block (OUT00 / OUT03 / OUT06)
- `input_blocks.3/6` and `output_blocks.3/6` in SDXL are down/upsamplers without attention; they map from `down_blocks_*.downsamplers` / `up_blocks_*.upsamplers`.

**Cross-check requirement:** implement the mapping from the published SDXL conversion tables (LDM ↔ diffusers), then verify with a unit test that every UNet key of a real SDXL header maps to exactly one slot and that the IN03/IN06/OUT03/OUT06 sampler slots are not silently folded into neighbours. Use a header dumped from `RealTastic_Pro_V2` on the pod (header only, a few KB).

**SD 1.5 (decided: supported, global Alpha only).** SD 1.5 UNets have 12 input and 12 output blocks, so the 20 SDXL slots do not apply. When Model A is detected as SD 1.5:
- the Easy / Blocks slider panel is **hidden automatically** and replaced by the note *"SD 1.5 model detected — per-block sliders apply to SDXL / Pony only. This merge uses the global Alpha for the whole model."*;
- every tensor (UNet, `cond_stage_model.*` text encoder, VAE) uses the global Alpha;
- LoRA Bake-in into an SD 1.5 checkpoint behaves the same way (global strength only);
- SD 1.5 + SDXL inputs together are refused (architecture mismatch).

### 2.6 Easy semantic sliders
Easy mode exposes plain-language groups; each group maps to a weighted set of blocks. Proposed groups (our own heuristic weights, to be tuned on the pod):
- **Style & colour** — BASE, IN00–IN01, OUT07–OUT08
- **Composition & background** — IN02–IN03, OUT05–OUT06
- **Anatomy & pose** — IN04–IN05, MID, OUT03–OUT04
- **Face & identity** — IN06–IN07, OUT01–OUT02
- **Fine detail & texture** — IN08, OUT00–OUT01
- **Text encoders** — TE1/TE2 (separate)

Combination rule (defined explicitly to avoid ambiguity): for each block, take the **maximum** group contribution (`group_value × group_weight`) rather than an average, so adding a second group never *dilutes* the first. Clamp to slider range. Switching Easy → Blocks copies the computed 20 values into the block sliders so the user can fine-tune; switching back does not overwrite Easy values unless the user presses "Reset".

### 2.7 LoRA Bake-in
- Inputs: checkpoint, LoRA (incl. project epochs via `/workspace/models/loras/<slug>/` symlinks), global strength, Easy/Blocks sliders, optional VAE swap, precision, output name.
- Formula for standard LoRA: `W' = W + strength_block × (alpha / rank) × (up @ down)`. If `alpha` is missing, `alpha = rank` (scale 1). Conv LoRAs (4-D `lora_down`, 1×1 or k×k) handled via reshape / conv.
- **LoKr**: `ΔW = kron(w1, w2) × scale`; each factor full (`lokr_wN`) or decomposed (`lokr_wN_a @ lokr_wN_b`); scale = `alpha/dim` only when a factor is decomposed. Tucker-decomposed conv LoKr (`lokr_t2`) → reported unsupported in v1.
- **DoRA** (`dora_scale` present): `W' = (W + ΔW) × m / ‖W + ΔW‖`, norm per output channel (or input channel if the magnitude vector matches dim 1), then blend with original by block strength.
- **Key naming**: Kohya `lora_unet_*` / `lora_te*` (underscores), diffusers/PEFT `*.lora_A.weight` / `*.lora_B.weight` (dots, with optional `unet.`/`text_encoder.`/`text_encoder_2.` prefixes). Map LoRA module names to checkpoint keys using the SDXL LDM↔diffusers name conversion; TE mapping must handle both `lora_te1_text_model_encoder_layers_…` and PEFT `text_encoder.text_model.encoder.layers…`.
- **Dry run / match report**: before writing, report "matched N modules, unmatched M" with examples. If matched = 0, refuse with a clear error (wrong architecture or unsupported format) instead of writing an unchanged copy.
- LoHa (`hada_*`), OFT/BOFT, IA3, GLoRA: detect and refuse with a named message in v1.
- Multiple LoRAs in one bake (stretch): apply sequentially.

### 2.8 LoRA Merge
- **Exact method (default): rank concatenation.** `down' = cat([s_a·down_a, s_b·down_b])`, `up' = cat([up_a, up_b])`, output `alpha = rank'` so the scale is 1. Works across different ranks and alphas and preserves both LoRAs exactly. Output rank = rank_a + rank_b (file grows; shown in UI).
- Optional "compact" mode: SVD of the summed delta back to a chosen rank.
- Normalise module names across formats before matching; modules present in only one LoRA are kept, scaled.
- DoRA/LoKr inputs: refuse in v1 with a clear message (concatenation is not valid for them) — bake them into a checkpoint instead.

### 2.9 LoRA Extract
- `Δ = W_finetuned − W_base` per weight (UNet; TEs optional), reshape conv to 2-D, truncated SVD to rank, split singular values by square root, optional clamp by quantile, write Kohya-format keys with `alpha = rank`.
- GPU optional (faster SVD) but **CPU by default**; if GPU SVD returns non-finite values or OOMs, retry on CPU. Refuse to use GPU while training is running.
- Warn when architectures differ or key sets don't overlap well.

### 2.10 Model Inspector
- Header-only: file size, architecture, parameter count, dtype mix / precision, tensor counts per component (UNet / TE1 / TE2 / VAE).
- Metadata: modelspec fields, Kohya `ss_*` training settings, LoRA rank/alpha/network module, trigger-word frequencies (top tags), merge recipes (`sd_merge_*`) if present, and Plinth's own `plinth_*` recipe keys.
- Runs in Plinth process without torch (JSON header parse only) → instant.
- Optional SHA-256 (short hash for CivitAI lookup in Phase 2), computed in background with progress.

### 2.11 Output, precision, metadata, VAE swap
- Precision: `fp16`, `bf16`, `fp32`. Default = **same as Model A** (avoids silently downgrading bf16 → fp16). Warn if A is bf16 and user picks fp16.
- fp8 output is **out of scope for v1** (needs calibration; risk of quality loss). fp8 *inputs* with scale keys are dequantised on read; other quantised formats are refused.
- Metadata: copy A's `__metadata__` except stale merge info, add `plinth_merge_recipe` (JSON string: method, inputs by filename, alpha, block weights, options, seed, precision, app version, timestamp). All metadata values must be strings.
- VAE swap: replace `first_stage_model.*` with keys from the chosen VAE file (add prefix if missing). For "baked VAE" checkpoints keep the baked VAE unless swapped.
- Output naming: user name or auto `<A>__<method>__<B>__a<alpha>.safetensors`; sanitised; if exists, "keep both" adds `_2`, `_3`…; never overwrite an input file.
- Merged checkpoints go to `/workspace/models/checkpoints/` (top level, so `/api/models` and Forge see them); LoRA outputs to `/workspace/models/loras/`.

### 2.12 UI / UX (Alabaster Gallery Light)
- Add **Merge** to the top-bar nav: `Generate | LoRA Trainer | PNG Info | Merge`. Same `.nav-mode-btn` styling; sub-tabs as a segmented control like the trainer stepper.
- Layout: left column = inputs & method; right column = **method explanation card** + slider panel + job progress/result. Cards: white `--surface`, 1 px `--border`, radius 16, soft shadow; selected method highlighted with `--primary-soft` background and `--primary` border.
- **Method cards** show: name, one-sentence plain-English description, "Best for…", required models, and options relevant to that method only.
- **Unified slider component** (shared by Checkpoint Merge and LoRA Bake-in):
  - Mode toggle: **Easy** | **Blocks (20)**, plus the separate **Text Encoders** slider (decided, both Checkpoint Merge and LoRA Bake-in).
  - Auto-hidden with an explanatory note when an SD 1.5 model is selected (global Alpha only).
  - Easy: 6 labelled sliders with one-line descriptions, range 0–1 (bake-in allows up to 1.5).
  - Blocks: 20 compact rows in three groups (Input / Middle / Output + BASE & Text Encoders), each with a tiny description tooltip ("IN04–IN05: body structure"), numeric readout, and per-row reset.
  - Global controls: "Set all", "Reset", preset save/load, "Copy from Easy".
  - Sliders paired with number inputs (same pattern as the existing editable LoRA weight input).
- Progress: same progress-bar component as downloads/crops; Cancel button; result card with output filename, size, duration, match report, and buttons **"Use in Generate"** and **"Inspect"**.
- Running-job pill in the top bar (same style as the training indicator) so a merge started on the Merge tab is visible from anywhere.

### 2.13 Dependencies (Phase 1)
| Package | Where needed | Present? | Action |
| --- | --- | --- | --- |
| torch | merge worker | Yes, in Kohya venv (2.11.0+cu128) | Use Kohya Python subprocess; do not install into Plinth venv. |
| safetensors | merge worker | Yes, Kohya venv (0.8.0) | Same. |
| numpy | optional | Yes, Kohya venv (1.26.x) | Same. |
| Plinth venv | API/UI | unchanged | No new packages. |

Local dev/test on the box has no torch → unit tests for pure logic (block mapping, naming, header parsing, request validation) run without torch; tensor tests are marked `skipif(no torch)` and run on the pod (or in a temporary CPU-torch venv if desired).

### 2.14 Verification & tests (Phase 1)
- **Unit (synthetic tiny safetensors, written by hand with `struct`+JSON so no torch needed for header tests):** header reader, architecture detection, key normalisation, block mapping for checkpoint keys and Kohya/PEFT LoRA keys, Easy→blocks rule, output naming/collision, path-safety rejection.
- **Tensor unit (pod, Kohya python):**
  - Weighted Sum α=0 → identical to A; α=1 → identical to B (within dtype tolerance).
  - SLERP endpoints equal inputs; SLERP of identical models equals the model.
  - Add Difference with B == C → equals A.
  - TIES/DARE/TA with a single donor and density 1 → equals task arithmetic.
  - Per-block weight 0 on all blocks → equals A.
  - Bake-in with strength 0 → equals checkpoint; bake-in equals applying LoRA at runtime within tolerance (compare against diffusers `load_lora_weights` on a tiny model, Phase 3 test env).
  - LoRA merge by concatenation reproduces s_a·ΔA + s_b·ΔB exactly.
  - Extract then bake back at rank ≥ true rank reconstructs the fine-tune.
  - Streaming writer output is byte-identical to `safetensors.torch.save_file` for the same tensors; cancelled write leaves no `.part` and no final file.
  - RealTastic header: sanitizer keys (`.wrapped.`, stray TE2) are preserved/handled consistently; merged output loads in Forge Neo and Kohya.
- **Memory test:** merge two SDXL fp16 checkpoints; record peak RSS (target: well under 8 GB) and confirm no GPU allocation.
- **UI:** `node --check`, element-id presence tests, headless check that switching tabs during a job keeps progress and that reload reattaches.
- **Regression:** full existing pytest suite green.
- **Pod smoke test:** merge RealTastic with a second Pony checkpoint at α 0.3/0.5/0.7; bake a trained epoch LoRA at 0.8; generate with each in Forge Neo and compare visually with NeoMerger output using the same settings (quality parity check, not pixel parity).

### 2.15 Save Current Active Model (decided requirement #4)
**Purpose:** save the checkpoint that is currently loaded for generation **together with the VAE and text-encoder overrides currently attached to it** as one clean `.safetensors` file, so Michael can bake external text encoders / VAEs into a checkpoint.

**Where it appears**
- Merge sub-tab: button **"Save Current Active Model"**, with a summary card listing the resolved checkpoint, VAE and text encoders (or "built-in") before saving.
- Checkpoint Merge: Model A / B / C dropdowns offer **"Current active model (saved copy)"** as a source. If no saved copy exists yet, choosing it first runs Save Current Active Model.

**How it works (no GPU, no cross-process memory access)**
1. **Resolve the active state from settings, not from VRAM.**
   - Forge mode: read `GET /sdapi/v1/options` → `sd_model_checkpoint` and `forge_additional_modules` (list of extra module files: VAE and/or text encoders). Also consider the modules Plinth itself last sent from the Generate **VAE / Text Encoder** box (§4.8), because per-request overrides may not be written back to options.
   - Native mode (Phase 3): read the native engine's active checkpoint and override paths from `/api/engine/status`.
2. **Map names to files on disk.** Forge identifies checkpoints by `title` (name + hash) and modules by filename; resolve each against `/workspace/models/{checkpoints,vae,text_encoder}` (following the symlinks Forge uses). If a name can't be resolved uniquely → stop with a clear message.
3. **Detect and remap each override file** (see §5.8): classify as VAE, CLIP-L / TE1 or OpenCLIP-G / TE2; remap keys to the checkpoint's prefixes; verify shapes against the tensors being replaced.
4. **Dry-run report** before writing: components replaced, keys added/removed/renamed, any shape mismatches, output precision and estimated size.
5. **Stream-assemble** in the Kohya Python worker: checkpoint tensors in planned order, skipping the components being replaced, then the remapped override tensors; `.part` → atomic rename into `/workspace/models/checkpoints/`. Output precision defaults to the checkpoint's precision (exact `fp16` / `bf16` / `fp32`, no silent downcast). Metadata records `plinth_saved_active_model` (source checkpoint + override files).
6. Output naming: `<checkpoint>__with_<vae/te names>.safetensors`; never overwrite the source checkpoint.

If Forge Neo is offline and no native engine is active, the action is disabled with "No active model — load a checkpoint in Generate first", and the user can instead pick a checkpoint + VAE + text encoders manually (same assembly code path).

---
## 3. Phase 2 — Native CivitAI Browser & Model Manager tab

### 3.1 Scope
Browse/search CivitAI for checkpoints, LoRAs, VAEs **and text encoders / CLIP models** (decided requirement #4); view details, versions, preview images, trigger words and creator notes; download into `/workspace/models/{checkpoints,loras,vae,text_encoder}` with live progress; keep a local sidecar with trigger words / recommended settings; optional API key (already session-only in Plinth) for gated/early-access/NSFW downloads. Plus a **Model Manager** view of local files (size, type, hash, CivitAI match, delete with confirmation).

### 3.2 Backend modules
| Module | Responsibility |
| --- | --- |
| `app/services/civitai_client.py` | httpx client for `https://civitai.com/api/v1/models`, `/models/{id}`, `/model-versions/{id}`, `/model-versions/by-hash/{hash}`. Sends Bearer key if set. Timeouts, retry/backoff on 429/5xx, host fallback `civitai.red` like the existing downloader. Never logs the key or URLs containing `token=`. |
| `app/services/model_downloads.py` | Generalised downloader: destination by model type, `.part` files, **resume** via HTTP `Range`, disk-space pre-check, size verification, optional SHA-256 verification against CivitAI `files[].hashes.SHA256`, filename from Content-Disposition (RFC 5987 `filename*` supported), sanitisation, collision handling. Existing `/api/models/download/checkpoint` keeps working and can be re-pointed internally. |
| `app/services/model_registry.py` | Local inventory + sidecar metadata `<file>.plinth.json` (source URL, version id, trigger words, recommended weight/CFG/sampler notes, preview thumbnail path, sha256). Sidecars are ignored by model listings (only `.safetensors` listed). |
| `app/services/thumb_cache.py` | Cache preview images locally under `/workspace/plinth/cache/civitai/` and serve via `/api/civitai/thumb/{id}` so the browser doesn't hotlink and thumbnails work offline. |

### 3.3 API endpoints
| Method & path | Purpose |
| --- | --- |
| `GET /api/civitai/search?query=&types=&baseModels=&sort=&period=&nsfw=&cursor=` | Paged search (cursor pagination as returned by CivitAI). |
| `GET /api/civitai/models/{id}` | Model details + versions + files + images + trainedWords. |
| `GET /api/civitai/versions/{id}` | Version details (files, hashes, trigger words). |
| `POST /api/civitai/download` | `{version_id, file_id, type}` → job (shared JobManager, kind `download`). |
| `POST /api/downloads/{job_id}/cancel`, `POST /api/downloads/{job_id}/resume` | Cancel keeps the `.part` for resume; resume continues with Range. |
| `GET /api/downloads` | All download jobs (reattach after reload). |
| `GET /api/models/library` | Local inventory with sidecar info. |
| `DELETE /api/models/library/{kind}/{filename}` | Delete local file (UI confirmation; refuse if file is an input of a running job or currently selected training base). |
| `POST /api/models/library/identify` | Hash local file → CivitAI by-hash lookup → fill sidecar. |

### 3.4 UI / UX
- New top-bar tab **Models** (`Generate | LoRA Trainer | PNG Info | Merge | Models`), sub-tabs **Browse CivitAI** and **My Models**.
- Browse: search bar, filter chips (Checkpoint / LoRA / VAE / Text Encoder; SDXL / Pony / SD 1.5), sort (Highest Rated, Most Downloaded, Newest), NSFW toggle (off by default; blurred thumbnails when on).
- Card grid in gallery style: thumbnail, name, creator, type badge, base-model badge, download count. Click → details drawer: version selector, file list with size/precision/format, trigger words with **Copy**, creator notes, preview carousel.
- Download button → inline progress bar (reused component) with MB/s and ETA; Cancel / Resume; completed → "Available in Generate" toast.
- My Models: table grouped by type with size, detected architecture, trigger words, and actions Inspect (Phase 1 inspector), Use in Generate, Delete.
- Existing session API-key box reused (shown in Models tab too); key stays memory-only.

### 3.5 Dependencies (Phase 2)
Only `httpx` (already in Plinth requirements). No torch.

### 3.6 Verification & tests (Phase 2)
- Unit tests with a mocked httpx transport: search parsing, cursor pagination, 401/403 (key required) → friendly message, 404, 429 retry, redirect to CDN **drops Authorization header when redirect host differs** (don't leak key to third-party storage), Content-Disposition filename parsing (quoted, `filename*`, missing), path traversal in filenames (`../../x`), HTML error page returned with 200 → detected as not-a-safetensors (check header), resume with Range (206) and server ignoring Range (200 → restart), disk-space refusal, hash mismatch → file discarded.
- Existing downloader tests still pass.
- Pod smoke test: download one SD 1.5/SDXL LoRA, one VAE and one text encoder (lands in `/workspace/models/text_encoder` and is offered by the Generate VAE / Text Encoder box); confirm they appear in Generate/Trainer lists and Forge Neo after refresh.

---

## 4. Phase 3 — Native Generation Engine + LoRA Evaluation Lab

### 4.1 Scope
Native SDXL / Pony / SD 1.5 generation in a dedicated worker process (Kohya Python, diffusers), with Compel prompt weighting, LoRA hot-swapping, CLIP skip, VAE / external text-encoder selection (§4.8), 2-pass Hires Fix (latent or upscaler models, Hires CFG, hires steps), optional face detailer, live previews, instant cancel, VRAM handoff with JoyCaption/Kohya, Epoch × Weight grid, persistent searchable gallery with Reuse Settings, and a **Forge Neo fallback toggle**.

### 4.2 Backend modules
| Module | Responsibility |
| --- | --- |
| `app/workers/native_engine.py` | Long-lived worker process hosting pipelines; JSON-lines protocol (`load`, `generate`, `cancel`, `unload`, `status`). Exits on `unload`/idle timeout to free 100 % VRAM. |
| `app/workers/engine/loader.py` | `StableDiffusionXLPipeline.from_single_file` / `StableDiffusionPipeline.from_single_file` with local files only; handles RealTastic-style stray keys; dtype bf16 on L40S; VAE swap (`AutoencoderKL.from_single_file`). |
| `app/workers/engine/prompts.py` | Compel integration (`Compel`, `CompelForSDXL` with pooled embeds), `BREAK` handling, prompt weighting modes. |
| `app/workers/engine/loras.py` | Load multiple LoRAs via diffusers/PEFT, set per-adapter weights (`set_adapters`), hot-swap without reloading checkpoint, unload all. |
| `app/workers/engine/samplers.py` | Map Forge/A1111 sampler+scheduler names to diffusers schedulers (Euler a → `EulerAncestralDiscreteScheduler`, DPM++ 2M → `DPMSolverMultistepScheduler`, DPM++ 2M SDE, Karras/Exponential variants…). |
| `app/workers/engine/hires.py` | Pass 1 → decode or keep latents → upscale (latent interpolation or spandrel upscaler) → re-encode → pass 2 img2img with denoise, hires steps, Hires CFG. |
| `app/workers/engine/detailer.py` | Face detection → padded crop → upscale → img2img refine at low denoise → feathered paste back. |
| `app/workers/engine/metadata.py` | Write **A1111-compatible `parameters` PNG text** so the existing PNG Info tab and "Send to Generate" work unchanged. |
| `app/services/native_client.py` | Plinth-side manager for the worker: start, queue jobs, forward progress/previews, cancel, unload; integrates with GPU arbiter. |
| `app/services/gpu_arbiter.py` | Coordinates GPU users: native engine, Forge Neo, JoyCaption, Kohya. Before training/captioning: unload native engine; optionally ask Forge to unload (`/sdapi/v1/unload-checkpoint`). |
| `app/services/gallery_store.py` | Persistent index (`/workspace/gallery/index.jsonl` or SQLite) with full recipe per image; search/filter by prompt, LoRA, epoch, checkpoint, seed, date; **no 7-day prune** for indexed images (retention setting instead). Existing gallery route regex must be extended carefully or a new `/api/gallery/*` route added. |
| `app/services/eval_lab.py` | Build Epoch × Weight grid jobs and stress-test prompt sets; compose labelled grid image with Pillow. |

### 4.3 API endpoints
| Method & path | Purpose |
| --- | --- |
| `GET /api/engine/status` | Selected engine (`forge`/`native`), worker state, loaded checkpoint, VRAM. |
| `POST /api/engine/select` | `{engine: "forge" | "native"}` (persisted in a settings file, default `forge` until verified). |
| `GET /api/engine/models` | Local checkpoints/LoRAs/VAEs/upscalers/samplers without Forge (used by native mode and when Forge is offline). |
| `POST /api/native/txt2img` | Same payload shape as the current Generate request so the frontend can switch engines with minimal changes; returns same response shape (`images`, `info`, `parsed_info`, `gallery`). |
| `POST /api/native/hires-fix` | Post-generation hires (equivalent of `/api/forge/hires-fix`). |
| `GET /api/native/progress` | Step, total, preview image (small JPEG/WebP data URL), ETA. |
| `POST /api/native/interrupt` | Cancel current job at next step. |
| `POST /api/native/unload` | Free VRAM. |
| `POST /api/eval/grid` | Epoch × Weight grid job. |
| `GET /api/gallery`, `GET /api/gallery/{id}`, `POST /api/gallery/{id}/reuse`, `DELETE /api/gallery/{id}` | Persistent gallery. |

Frontend keeps calling `/api/forge/*` when engine = forge. A thin engine router in the frontend chooses endpoints based on `/api/engine/status`. Existing Forge routes are untouched.

### 4.4 UI / UX
- Generate tab: small **Engine: Forge Neo ▾ / Plinth Native** selector near the checkpoint picker, with a status dot. Hidden behind a setting until native passes the parity checklist.
- Live preview panel replaces/overlays the current image while sampling (update every N steps, configurable).
- **Cancel** button active during generation.
- **LoRA Evaluation Lab** panel: pick project → choose epochs (chips) and weights (e.g. 0.6, 0.8, 1.0) → fixed seed/prompt → grid with row = epoch, column = weight labels; click a cell → open image + Reuse Settings.
- Gallery drawer: search box + filters (checkpoint, LoRA, epoch, hires yes/no), thumbnails, details with full recipe, **Reuse Settings**, **Send to PNG Info**, download, delete.
- Same Alabaster tokens and components as existing tabs.

### 4.8 Generate: VAE / Text Encoder multi-select (decided requirement #4)
- Replace the single VAE dropdown in Generate with a **VAE / Text Encoder** multi-select box listing VAE files from `/workspace/models/vae` and text-encoder files from `/workspace/models/text_encoder` (plus CLIP files, if any). Selected items show as removable chips labelled **VAE**, **TE1 (CLIP-L)** or **TE2 (CLIP-G)**, with the label coming from header detection (§5.8), not the filename.
- Options **Automatic** (checkpoint's built-in modules) and **None** keep today's meaning.
- **Forge mode:** send the selection as `forge_additional_modules` (Forge's list of extra VAE / text-encoder modules) through the existing options/override path. Today's `override_settings.sd_vae` handling stays as a fallback only if the installed Forge Neo build does not accept `forge_additional_modules` per request (verify on the pod). Hires Fix keeps `hr_additional_modules: ["Use same choices"]` so the hires pass uses the same modules.
- **Native mode (Phase 3):** the native engine loads the selected VAE (`AutoencoderKL.from_single_file`) and replaces the matching text encoder(s) in the pipeline, using the same detection and key remapping as §2.15.
- The selection is recorded in PNG metadata (`VAE:`, and a text-encoder entry) so PNG Info / Reuse Settings can restore it.
- Works together with **Save Current Active Model** (§2.15): whatever is attached here is what gets baked.

### 4.5 Dependencies (Phase 3)
| Package | Kohya 28.1 venv | Notes |
| --- | --- | --- |
| torch 2.11.0+cu128 | present | use as is |
| diffusers 0.40.0 | present | use as is; `from_single_file` for SDXL/SD1.5 |
| transformers 5.17.0 | present | Compel 2.6 requires `transformers>=5,<6` → compatible |
| accelerate 1.15.0 | present | needed by diffusers device handling |
| safetensors 0.8.0 | present | |
| **compel 2.6.0** | not listed | install into a **separate overlay** or Kohya venv only if `pip install --dry-run` shows no changes to pinned packages; pyparsing dependency is harmless |
| **spandrel 0.4.2** (upscaler models: ESRGAN/4x-UltraSharp) | not listed | pure-python, depends on torch/torchvision/safetensors/numpy/einops; check dry-run |
| face detector | not present | **Avoid ultralytics** (pulls opencv variants, many extras) and mediapipe (opencv-contrib). Prefer an ONNX face detector (e.g. YuNet via `opencv-python` 4.10 already in Kohya venv) or a small YOLO-face ONNX via `onnxruntime` if present. Decide after checking pod `pip freeze`. |

Recommended isolation: create `/workspace/plinth/engine-pkgs` via `pip install --target` **only** for compel/spandrel and add it to the worker's `PYTHONPATH`, so the Kohya venv itself is never modified. Verify with `pip check` in the Kohya venv afterwards.

### 4.6 Parity checklist vs Forge Neo (acceptance for making native default)
1. Same checkpoint, prompt, seed, sampler, steps, CFG, size → visually equivalent composition/quality (not pixel-identical).
2. Prompt weighting `(word:1.2)`, `((word))`, `[word]`, escaped parentheses.
3. `BREAK` splits chunks.
4. LoRA syntax `<lora:name:weight>` in prompt and UI chips produce the same strength.
5. Pony score tags and **CLIP skip 2** behave like Forge.
6. Hires Fix: upscaler None/Latent vs model upscalers, `hr_second_pass_steps = 0` meaning "same as steps", Hires CFG blank/0 = base CFG.
7. PNG metadata readable by Plinth PNG Info and Forge/A1111.
8. Speed within ~15 % of Forge Neo on L40S.

### 4.7 Verification & tests (Phase 3)
- Unit (no GPU): sampler-name mapping, hires size rounding (reuse `round_to_8`/`hires_target_size`), `hr_second_pass_steps = 0` handling, Hires CFG fallback, A1111 metadata string builder → parsed back by `parse_a1111_parameters`, gallery index search, grid job expansion (epochs × weights count and seeds).
- Worker protocol tests with a fake engine (mock mode) for progress, cancel, unload.
- GPU tests on pod: load RealTastic, generate, hot-swap LoRA epochs, hires, detailer, cancel mid-run, unload → `nvidia-smi` shows ~0 MB for the worker.
- Handoff test: generate natively → start JoyCaption → start Kohya training; confirm no OOM and training speed unchanged.
- Regression: full suite; Forge mode behaves exactly as before.

---
## 5. Pre-Flight Bug, Conflict & Risk Audit

Severity: **High** = can break existing features, corrupt models or crash the pod; **Med** = wrong results or confusing UX; **Low** = polish.

### 5.1 Dependencies & versions
| ID | Sev | Risk | Mitigation |
| --- | --- | --- | --- |
| D-1 | High | Plinth's venv has **no torch/safetensors/numpy**. Adding CUDA torch there costs several GB of disk and download time on every fresh pod and duplicates the Kohya install. | Run all tensor work in subprocesses with the **Kohya Python** (`/venv/bin/python` or `/venvs/kohya_ss/bin/python`, same detection as JoyCaption). Keep header-only inspection in pure Python. |
| D-2 | High | Installing/upgrading packages in the Kohya venv could change Kohya's pins (diffusers 0.40.0, transformers 5.17.0, accelerate 1.15.0, safetensors 0.8.0, numpy <2) and break training. | Phase 1/2 add nothing. Phase 3 extras (compel, spandrel) go to a `--target` overlay dir on the worker's `PYTHONPATH`; run `pip install --dry-run` and diff `pip freeze` first; `pip check` after. |
| D-3 | Med | Older docs/search results cite Kohya 26.x pins (diffusers 0.32, transformers 4.54). Building against those would be wrong for image 28.1.0 (torch 2.11, transformers 5.x). | Pins above come from Kohya_ss `v28.1.0` `pyproject.toml`/`uv.lock`; **confirm on the live pod** with `/venv/bin/python -m pip freeze` before Phase 3. |
| D-4 | Med | Compel / diffusers API drift (e.g. `CompelForSDXL` pooled outputs, scheduler constructor kwargs). | Pin exact versions in the overlay; add a startup self-test that imports and reports versions in `/api/engine/status`. |
| D-5 | Med | Face detector packages (ultralytics, mediapipe) drag in different OpenCV builds that can replace `opencv-python 4.10.0.84`. | Use OpenCV's built-in YuNet ONNX detector or onnxruntime with an ONNX model; no new OpenCV packages. |
| D-6 | Low | Box/dev environment has no GPU/torch → tensor tests can't run locally. | Pure-Python tests locally; tensor tests `skipif` and run on pod as part of smoke test. |
| D-7 | Low | Python mismatch: Plinth venv 3.13, Kohya 3.11. Worker modules must not use 3.12+/3.13-only syntax if run by Kohya Python? (3.13-only syntax would fail on 3.11.) | Write worker code compatible with Python 3.11. |
| D-8 | Med | `runpod/start.sh` clones `https://github.com/GBMe-Build/sdxl-lora-studio.git`, while the repo is `GBMe-Build/plinth`. If the names diverged, pods may boot an old build or fail to update. The README template Docker Command also clones `sdxl-lora-studio`. | **Decided:** change `REPO_URL` in `runpod/start.sh` to `https://github.com/GBMe-Build/plinth.git` and update the matching README Docker Command, as part of Phase 1. If the old repo name redirects on GitHub, behaviour is unchanged; if not, fresh pods start cloning the right repo. `STUDIO_DIR=/workspace/sdxl-lora-studio` is only a local folder name and can stay. Confirm the RunPod template's Docker Command too. Not changed yet (planning only). |

### 5.2 VRAM, RAM & disk
| ID | Sev | Risk | Mitigation |
| --- | --- | --- | --- |
| M-1 | High | Loading SDXL checkpoints fully: fp16 ≈ 6.5–6.9 GB each; A + B (+ C) + fp32 working copies + output can exceed 30–40 GB host RAM, and **task-vector methods with multiple donors** need more temporaries. Host RAM per pod is not guaranteed. | Lazy per-tensor loading (`safe_open`), one tensor at a time, fp32 compute only for the current tensor, streaming write. Estimate RAM in preflight from header sizes; heavy-job slot = one merge at a time. |
| M-2 | High | Writing output directly to the final filename leaves a truncated model in dropdowns if the job fails, is cancelled, or the pod stops. | Hidden `.<name>.<jobid>.part`, fsync, size-vs-header check, atomic `os.replace`; abort removes `.part`; startup sweep deletes stale `.part` files older than N hours. Hidden dotfiles are not listed by `*.safetensors` globs. |
| M-3 | Med | Merge on GPU would compete with Forge Neo / training for VRAM. | Merge/bake/extract default to **CPU**; GPU only optional for SVD extract and only when training is idle. |
| M-4 | High | Phase 3: native engine + Forge Neo + JoyCaption + Kohya on one L40S (48 GB). Forge keeps its checkpoint loaded; JoyCaption 4-bit uses several GB; SDXL training needs most of the card. | GPU arbiter: native worker unloads (process exit) before captioning/training, same guarantee as JoyCaption's "freed 100 %". Optionally call Forge `/sdapi/v1/unload-checkpoint` before training when native/Forge idle. Refuse to start native generation while training runs (clear message). |
| M-5 | Med | Container disk: 6.5 GB merges + `.part` copies + CivitAI downloads + sanitized `.kohya_cache` copies fill the disk; a full disk corrupts writes. | Pre-check `shutil.disk_usage` for output size × 1.1 (+ download size); show free space in Merge/Models tabs; warn under 15 GB free. Note README lists 50 GB container disk option vs 100 GB volume. |
| M-6 | Low | bf16 tensors can't be written via numpy directly. | Streaming writer converts via `view(torch.uint8)` on CPU contiguous tensors (works for bf16/fp8). Test included. |
| M-7 | Low | Existing gallery prune deletes `plinth_*.png` older than 7 days. A persistent gallery would silently lose images. | Phase 3 gallery uses its own index and retention setting; change prune to skip indexed/kept images. |

### 5.3 SDXL / Pony key layouts
| ID | Sev | Risk | Mitigation |
| --- | --- | --- | --- |
| K-1 | High | Checkpoints may store UNet keys with or without `model.diffusion_model.` prefix (A1111/Comfy vs other savers); diffusers-format single files use `down_blocks/up_blocks`. Merging by raw key names would silently skip tensors. | Normalise prefixes for matching; detect diffusers-format files and convert names (or refuse in v1 with a clear message). Report unmatched key counts in the result. |
| K-2 | High | Tensors present in A but missing in B (or shape mismatch, e.g. different VAE or TE sizes) — naive merge crashes or drops keys. | Missing in donor → keep A; shape mismatch → keep A and count/report. Never drop keys silently. |
| K-3 | High | RealTastic-style `.wrapped.` token-embedding keys and stray HF-style TE2 duplicates (already handled for Kohya by the sanitizer). A merge must not reintroduce or duplicate them, and outputs used for training must still pass the sanitizer. | Preserve keys as in A; run `plan_key_changes` on outputs in tests; training path already sanitizes at start, so keep that unchanged. |
| K-4 | Med | Kohya LoRA names use underscores (`lora_unet_down_blocks_0_attentions_0_...`) and module names can contain underscores themselves; naive splitting is ambiguous. | Match against the checkpoint's converted module names (build a lookup of expected LoRA names from checkpoint keys) instead of parsing underscores. |
| K-5 | Med | LoRA alpha missing, rank from shape; DoRA magnitude axis; LoKr scaling rules differ for full vs decomposed factors. Wrong scale = too strong/weak bake. | Implement rules in §2.7; unit tests with synthetic LoRAs for each case; dry-run report shows computed scales. |
| K-6 | Med | Kohya epoch LoRAs are symlinks in `/workspace/models/loras/<slug>/` → same file listed twice or broken symlink. | Registry de-duplicates by resolved real path and skips broken links. |
| K-7 | Med | SD 1.5 has 12 input/output blocks, not SDXL's 9 → the 20-slot sliders are wrong for SD 1.5. DiT models (Flux, Anima…) have different layouts entirely. | **Decided:** SD 1.5 merges are allowed with global Alpha only; the Easy / 20-block sliders auto-hide with a clear note when SD 1.5 is detected (§2.5). Unsupported architectures refused with a named message. SD 1.5 detection: no `conditioner.embedders.1.*` keys and `cond_stage_model.*` present. |
| K-8 | Med | fp8 checkpoints with `weight_scale`/`scale_weight` keys: raw fp8 values from different files are on different scales; scale keys could be merged as if they were weights. | Dequantise on read (multiply by scale), exclude scale/aux keys from output, save in chosen float precision. Other quantised formats refused. |
| K-9 | Low | bf16 → fp16 downcast can clip values and degrade quality. | Default output precision = A's; warn on downgrade. |
| K-10 | Low | Merged model keeps A's `modelspec`/hash metadata, so CivitAI/other tools may misidentify it. | Keep descriptive metadata, drop stale hashes, add `plinth_merge_recipe`. |

### 5.4 Generation parity (Phase 3)
| ID | Sev | Risk | Mitigation |
| --- | --- | --- | --- |
| G-1 | High | Seeds: diffusers RNG differs from A1111/Forge (CPU vs CUDA generator, noise generation), so same seed ≠ same image. Users comparing epochs may think something broke. | Document "same seed = repeatable within the same engine"; record `engine` in metadata; don't promise pixel parity. |
| G-2 | High | Prompt weighting: diffusers has no built-in A1111 weighting; Compel supports `(word)1.2` syntax, not A1111's `(word:1.2)`, and handles `++`/`(())` differently. | Convert A1111 syntax to Compel syntax in `prompts.py`; add tests for nested/escaped parentheses; choose Compel interpretation and document it. |
| G-3 | Med | `BREAK` keyword not handled by default pipelines. | Split on BREAK into chunks and concatenate embeddings (pad to chunk multiples of 77). |
| G-4 | Med | `<lora:...>` tags inside prompts: diffusers doesn't parse them. | Parse and strip tags, apply as adapters with weights (same regex as `png_info.LORA_TAG_RE`). |
| G-5 | Med | CLIP skip: A1111/Forge "2" means penultimate layer; diffusers `clip_skip` counts differently (diffusers SDXL uses penultimate by default). Pony expects CLIP skip 2. | Map explicitly; test Pony outputs with clip skip auto/1/2 vs Forge. |
| G-6 | Med | Hires: `hr_second_pass_steps = 0` means "use first-pass steps" in A1111; Hires CFG blank/0 means base CFG (Plinth already normalises this for Forge). Latent upscale vs pixel upscaler + re-encode differ. | Reuse existing normalisation semantics; implement both latent and spandrel upscalers; tests for 0-steps and CFG fallback. |
| G-7 | Med | Sampler names differ (Forge "Euler a", "DPM++ 2M", schedulers "Karras"). | Explicit mapping table; unknown sampler → clear error, not silent fallback. |
| G-8 | High | PNG metadata: diffusers writes none by default. Without A1111 `parameters` text, PNG Info and Send to Generate break for native images. | `metadata.py` writes A1111-format `parameters` (prompt, negative, Steps, Sampler, Schedule type, CFG scale, Seed, Size, Model, VAE, Clip skip, Lora hashes optional, Hires fields, "Engine: Plinth Native"). Round-trip test through `parse_a1111_parameters`. |
| G-9 | Med | LoRA loading: diffusers/PEFT SDXL LoRA loading can fail on some Kohya formats or fuse unexpectedly; hot-swap must not accumulate adapters. | Use named adapters, `set_adapters` with weights, `unload_lora_weights`/`delete_adapters` when list changes; test repeated swaps for VRAM growth. |
| G-10 | Low | Kohya-trained LoRAs with TE and UNet parts; weight applied separately in some UIs. | Apply single weight to all parts, matching Forge default. |
| G-11 | Med | Forge Neo's `hr_additional_modules` crash was fixed in Plinth's proxy; native path must not inherit Forge-specific payload quirks. | Native request normaliser separate from `normalize_txt2img_overrides`; share only pure helpers. |

### 5.5 UI & state
| ID | Sev | Risk | Mitigation |
| --- | --- | --- | --- |
| U-1 | Med | Switching tabs or reloading during a merge/download/generation loses progress display. | Jobs owned by backend; UI reattaches via `GET /api/jobs?active=1` (like `/api/training/active`); top-bar job pill. |
| U-2 | Med | New merged checkpoint / downloaded model doesn't appear in Generate because Forge caches its checkpoint list, and Plinth's Generate list comes from `/api/forge/sd-models`. Trainer list comes from `/api/models`. | `model_registry` bumps a version counter on any new/removed model; on job completion call Forge `/sdapi/v1/refresh-checkpoints` (and `refresh-loras`, `refresh-vae`) best-effort; frontend reloads both lists when the counter changes. |
| U-3 | Med | Merged outputs written into subfolders or hidden cache folders would be invisible (`/api/models` lists top-level `*.safetensors` only). | Write merged checkpoints to top level of `checkpoints/`. |
| U-4 | Low | Top bar gets crowded with 5 tabs on narrow screens. | Allow nav to wrap/scroll; test at 1280 px and laptop widths. |
| U-5 | Med | A syntax error in new JS kills all buttons (seen before). | Keep `node --check` guard; put new tab code in separate JS files loaded after app.js, each guarded. |
| U-6 | Low | Slider state lost on tab switch. | Persist Merge form state in `localStorage` (no secrets) or keep DOM alive (don't re-render on tab switch). |
| U-7 | Med | Two browser tabs start conflicting merges. | Backend heavy-job slot returns 409 with "A merge is already running". |

### 5.6 CivitAI
| ID | Sev | Risk | Mitigation |
| --- | --- | --- | --- |
| C-1 | Med | Existing downloader **always requires** an API key, but many public models download without one. | Phase 2 tries without key first; on 401/403 ask for key with explanation. Keep existing endpoint behaviour unchanged. |
| C-2 | High | Key leakage: following redirects to CDN/storage hosts can forward the `Authorization` header; download URLs may include `?token=`. | Use Bearer header only; strip auth headers on cross-host redirects (httpx does this by default for Authorization on cross-origin redirects — verify with test); never log URLs with query strings; keep key memory-only. |
| C-3 | Med | Gated / early-access / some NSFW files require login or purchase → HTML page or JSON error saved as ".safetensors". | Check status codes and content type; validate safetensors header after download; discard invalid files with a clear message. |
| C-4 | Med | Filename from Content-Disposition may contain paths, quotes, RFC 5987 encoding or unusual extensions (`.ckpt`, `.zip`, `.pt`). Existing code only uses it when default name is `civitai_model_*`. | Parse robustly, `Path(...).name`, sanitise, allow only known model extensions, collision suffix. |
| C-5 | Med | Interrupted downloads restart from zero; partial files. | Keep `.part`, resume with `Range`; handle servers that ignore Range. |
| C-6 | Med | Wrong folder: LoRA saved to checkpoints, VAE to loras, text encoder to VAEs. | Destination chosen from CivitAI model `type` (Checkpoint, LORA, LoCon, DoRA, VAE, TextualInversion, and text encoders) with user override. Text encoders go to `/workspace/models/text_encoder` (decided). CivitAI has no dedicated "Text Encoder" type, so detect them by inspecting the downloaded header (§5.8) and offer the destination in the download drawer. |
| C-7 | High | Disk full on 100 GB volume during multi-GB downloads. | Pre-check free space vs `files[].sizeKB`; abort cleanly if space runs out. |
| C-8 | Low | Corrupt download. | Compare size and optional SHA-256 with CivitAI hashes. |
| C-9 | Low | Preview images may be NSFW or hotlink-blocked. | Local thumbnail cache; blur when NSFW toggle off. |
| C-10 | Low | API rate limits (429). | Backoff, cache search results briefly. |

### 5.7 Licensing & safety
| ID | Sev | Risk | Mitigation |
| --- | --- | --- | --- |
| L-1 | High | Copying NeoMerger code (CC BY-NC 4.0) into Plinth would impose non-commercial terms and attribution obligations. | Clean-room implementation from papers/public algorithm descriptions; don't copy Easy-mode tables or UI text; note provenance in code comments. |
| L-2 | Med | Deleting models from Model Manager is destructive. | Confirmation dialog naming the file; refuse deletion of files in use. |
| L-3 | Low | `.ckpt` pickle files can execute code on load. | v1 accepts `.safetensors` only. |

### 5.8 VAE / Text Encoder multi-select & Save Current Active Model (requirement #4)

**Component key layouts (what goes where inside a checkpoint)**

| Component | Standalone file keys (typical) | SDXL / Pony checkpoint keys | SD 1.5 checkpoint keys |
| --- | --- | --- | --- |
| VAE | `encoder.*`, `decoder.*`, `quant_conv.*`, `post_quant_conv.*` (diffusers) or already `first_stage_model.*` | `first_stage_model.*` | `first_stage_model.*` |
| CLIP-L (TE1) | `text_model.embeddings.*`, `text_model.encoder.layers.*`, `text_model.final_layer_norm.*` (optionally under `transformer.` or with `cond_stage_model.` / `text_model.` prefixes) | `conditioner.embedders.0.transformer.text_model.*` | `cond_stage_model.transformer.text_model.*` |
| OpenCLIP-G (TE2) | `text_model.encoder.layers.*` (HF-style) or `transformer.resblocks.*`, `token_embedding`, `positional_embedding`, `text_projection`, `ln_final` (OpenCLIP-style); sometimes already `conditioner.embedders.1.model.*` | `conditioner.embedders.1.model.*` (OpenCLIP naming) | — (SD 1.5 has no TE2) |

| ID | Sev | Risk | Mitigation |
| --- | --- | --- | --- |
| T-1 | High | Plinth runs in a separate process from Forge Neo and cannot read Forge's live GPU weights. | Not needed: resolve the active checkpoint and `forge_additional_modules` from `/sdapi/v1/options` (plus the modules Plinth last applied), find the files on disk, and stream-assemble on CPU in the Kohya Python worker. No VRAM spike; output keeps the checkpoint's precision. In native mode, read the engine's active paths from `/api/engine/status`. |
| T-2 | High | "Active" state can be stale: per-request `override_settings` are restored afterwards (`override_settings_restore_afterwards: true`), so `/sdapi/v1/options` may not reflect what the last image used; Forge may also still be loading when queried. | Plinth records the module selection it last sent for generation and shows both in the summary card; the user confirms the resolved list before saving. Query options only when Forge reports idle. |
| T-3 | High | Forge names checkpoints by `title` (e.g. `name.safetensors [hash]`), modules by filename; names may not match disk paths directly, and symlinks point elsewhere. | Resolve via Forge's `/sdapi/v1/sd-models` (`title` → `filename`) and module lists; follow symlinks; require a unique match inside allowed model roots; otherwise stop with a clear message. |
| T-4 | High | **CLIP-L vs OpenCLIP-G mix-up.** Standalone CLIP-L and CLIP-G files can share the same HF-style key names (`text_model.encoder.layers...`), so names alone can't tell them apart. Putting CLIP-L where TE2 belongs (or vice versa) corrupts the checkpoint. | Detect by tensor shapes from the header: token embedding / hidden size **768 → CLIP-L (TE1)**, **1280 → OpenCLIP-G (TE2)**; layer count (CLIP-L 12, OpenCLIP-G 32) as a second check; `encoder.conv_in.weight` / `decoder.conv_in.weight` (or `first_stage_model.` prefix) → VAE. Show the detected role as a chip; refuse mismatches. |
| T-5 | High | **Prefix remapping.** Standalone files use different prefixes than inside checkpoints (table above). Naive copying adds unknown keys and leaves old ones. | Remap to the target checkpoint's prefixes; remove the replaced component's old keys, including RealTastic-style stray TE2 duplicates and `.wrapped.` variants recorded by the sanitizer; verify every remapped key exists in the target layout or is a known equivalent. |
| T-6 | High | **TE2 naming conversion.** HF-style CLIP-G (`text_model.encoder.layers.N.self_attn.q_proj`) must become OpenCLIP-style (`transformer.resblocks.N.attn.in_proj_weight`, with q/k/v concatenated) as stored in SDXL checkpoints. Wrong conversion = broken text encoding. | Use the standard published conversion (same mapping diffusers/transformers use for OpenCLIP); verify shapes after conversion; round-trip test: save active model with the checkpoint's own TE2 re-supplied → output equivalent to the original. |
| T-7 | Med | Shape mismatch (e.g. SD 1.5 CLIP-L vs SDXL TE1 both 768-wide but different layer usage, or a VAE with different latent channels). | Compare each remapped tensor's shape with the tensor it replaces; any mismatch blocks the save. SD 1.5 checkpoints: allow VAE + CLIP-L only; refuse TE2. |
| T-8 | Med | Text encoder files saved as `.bin`/`.pt`, in subfolders (HF folder layout), or fp8. | v1 accepts `.safetensors` only; list subfolder files one level deep; dequantise fp8 with scale keys; refuse other quantised formats. |
| T-9 | Med | Selecting two VAEs, or two TE1 / two TE2 files, in the multi-select. | The box enforces at most one VAE, one TE1 and one TE2; conflicting picks replace the earlier one with a notice. |
| T-10 | Med | Forge Neo module API: the exact option name/behaviour of `forge_additional_modules` (global option vs per-request override) is not verified on this box (Forge Neo isn't installed here). Today's Generate sends the VAE via `override_settings.sd_vae`. | Verify on the pod against the installed Forge Neo build; keep `sd_vae` as fallback for VAE-only selections; confirm Hires Fix with modules attached keeps `hr_additional_modules: ["Use same choices"]`. |
| T-11 | Med | Forge Neo doesn't scan `/workspace/models/text_encoder` by default (only `Stable-diffusion`, `Lora`, `VAE` are symlinked today). | Add a symlink `/workspace/forge-neo/models/text_encoder → /workspace/models/text_encoder` (or pass the folder via Forge's module-dir option) in `install_forge_neo.sh`; verify module listing on the pod. Create the folder in `start.sh`. |
| T-12 | Low | Output checkpoint keeps stale hashes/metadata, so tools may misidentify it. | Drop stale hashes, add `plinth_saved_active_model` metadata listing source files. |
| T-13 | Low | Native engine (Phase 3) loads external TEs differently from Forge (tokenizer files, config). Single-file text encoders have no tokenizer. | Reuse the pipeline's tokenizers/configs from the checkpoint and load only weights from the external file; test CLIP skip still applies. |
| T-14 | Med | CivitAI lists standalone text encoders under other types, so type-based routing can misfile them. | After download, inspect the header (§T-4) and suggest moving to `/workspace/models/text_encoder`; show detected role in My Models. |

---

## 6. Delivery order & checkpoints
1. **Phase 1a**: shared jobs, safetensors IO, streaming writer, inspector, Weighted Sum + SLERP, 20-block sliders.
2. **Phase 1b**: remaining methods, Easy sliders, SD 1.5 global-Alpha merges, LoRA bake-in (standard LoRA, then LoKr/DoRA), LoRA merge, extract, presets, Merge tab UI, **Save Current Active Model**, repo URL fix in `runpod/start.sh` + README.
3. **Pod verification** of Phase 1 vs NeoMerger outputs; fix; then Phase 2.
4. **Phase 2**: CivitAI client, robust downloader (incl. text encoders → `/workspace/models/text_encoder`), Models tab, Model Manager. Generate **VAE / Text Encoder** multi-select for Forge mode ships with Phase 1 or 2 (shared detection code from §2.15).
5. **Phase 3**: native engine behind toggle (Forge default) → parity checklist → Evaluation Lab + persistent gallery → decide whether native becomes default.

Each phase: full existing test suite green, pod smoke test, no changes to Forge routes.

## 7. Locked-In Decisions (Michael's review)
1. **SD 1.5 checkpoint merges: yes.** Phase 1 allows SD 1.5 merges using the global Alpha; the Easy / 20 SDXL block sliders auto-hide with a clear note when SD 1.5 is detected (§2.5, K-7).
2. **Separate Text Encoders slider: yes.** Kept on both LoRA Bake-in and Checkpoint Merge (§2.5, §2.12).
3. **Repo URL: yes.** `runpod/start.sh` (and the matching README template command) will clone from `https://github.com/GBMe-Build/plinth.git` instead of `sdxl-lora-studio` (D-8). Planned only; not changed yet.
4. **VAE / Text Encoder multi-select + Save Current Active Model: yes.**
   - Generate (Forge Neo proxy mode via `forge_additional_modules`, and Phase 3 native engine): the VAE dropdown becomes a **VAE / Text Encoder** multi-select so external VAE and text-encoder files (CLIP-L / TE1, CLIP-G / TE2) from `/workspace/models/vae` and `/workspace/models/text_encoder` can be attached during generation (§4.8).
   - Merge tab: **Save Current Active Model** action, also offered as a source in Checkpoint Merge, bakes the currently loaded checkpoint with its active VAE and text-encoder overrides into one clean `.safetensors` (§2.15).
   - CivitAI browser (Phase 2): can also download text encoders / CLIP models into `/workspace/models/text_encoder` (§3.1).
   - Pre-flight traps: §5.8.
