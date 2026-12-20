"""FastAPI routes for Plinth Phase 1 — Native Merge & LoRA Tools + Save Current Active Model."""

from __future__ import annotations

import asyncio
import shutil
import threading
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel, Field

from app.config import get_paths
from app.services.forge_proxy import ForgeOfflineError, forge_request
from app.services.merge_catalog import MERGE_METHODS_BY_ID, get_catalog_payload
from app.services.merge_jobs import (
    delete_preset,
    list_all_override_modules,
    list_merge_models,
    list_presets,
    merge_job_manager,
    resolve_allowed_model_path,
    resolve_output_path,
    run_worker_sync,
    save_preset,
)
from app.services.safetensors_io import (
    clear_safetensors_metadata,
    detect_module_role,
    inspect_safetensors,
)

router = APIRouter()

# Tracks the latest checkpoint & VAE/TE overrides sent from Generate so Save Active Model
# knows about per-request overrides even when Forge restores options afterwards.
_ACTIVE_GEN_LOCK = threading.Lock()
_ACTIVE_GEN_STATE: dict[str, Any] = {
    "checkpoint": None,
    "modules": [],
}


def record_generate_active_state(
    checkpoint: Optional[str] = None,
    modules: Optional[list[str]] = None,
) -> None:
    with _ACTIVE_GEN_LOCK:
        if checkpoint is not None:
            _ACTIVE_GEN_STATE["checkpoint"] = str(checkpoint).strip() or None
        if modules is not None:
            _ACTIVE_GEN_STATE["modules"] = [str(m).strip() for m in modules if str(m).strip()]


def get_recorded_generate_state() -> dict[str, Any]:
    with _ACTIVE_GEN_LOCK:
        return {
            "checkpoint": _ACTIVE_GEN_STATE["checkpoint"],
            "modules": list(_ACTIVE_GEN_STATE["modules"]),
        }


def _trigger_forge_refresh_best_effort(job: dict[str, Any]) -> None:
    """Best-effort refresh of Forge Neo model/LoRA dropdowns after a merge job completes."""
    kind = job.get("kind", "")
    endpoints = ["/sdapi/v1/refresh-checkpoints"]
    if kind in ("lora_merge", "lora_extract"):
        endpoints = ["/sdapi/v1/refresh-loras"]

    async def _do_refresh() -> None:
        for ep in endpoints:
            try:
                await forge_request("POST", ep, timeout=15.0)
            except Exception:
                pass

    def _runner() -> None:
        try:
            asyncio.run(_do_refresh())
        except Exception:
            pass

    threading.Thread(target=_runner, daemon=True).start()


merge_job_manager.set_on_complete(_trigger_forge_refresh_best_effort)


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class DonorSpec(BaseModel):
    path: str
    weight: float = Field(default=1.0, ge=0.0, le=4.0)


class CheckpointMergeRequest(BaseModel):
    method: str = "weighted_sum"
    model_a: str
    model_b: Optional[str] = None
    donors: list[DonorSpec] = Field(default_factory=list)
    model_c: Optional[str] = None
    vae_path: Optional[str] = None
    output_name: str = ""
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    slider_mode: str = Field(default="easy")  # "global" | "easy" | "blocks"
    easy_weights: dict[str, float] = Field(default_factory=dict)
    block_weights: dict[str, float] = Field(default_factory=dict)
    text_encoder_weight: Optional[float] = None
    density: float = Field(default=0.5, ge=0.01, le=1.0)
    epsilon: float = Field(default=0.1, ge=0.0, le=0.49)
    gamma: float = Field(default=0.01, ge=0.0, le=0.49)
    nuslerp_rowwise: bool = False
    norm_clamp: bool = False
    precision: str = Field(default="fp16")  # fp16 | bf16 | fp32
    save_metadata: bool = True
    seed: int = 42


class LoraBakeRequest(BaseModel):
    checkpoint_path: str
    lora_path: str
    output_name: str = ""
    vae_path: Optional[str] = None
    strength: float = Field(default=1.0, ge=-2.0, le=2.0)
    slider_mode: str = Field(default="easy")  # "global" | "easy" | "blocks"
    easy_weights: dict[str, float] = Field(default_factory=dict)
    block_weights: dict[str, float] = Field(default_factory=dict)
    text_encoder_weight: Optional[float] = None
    precision: str = Field(default="fp16")
    save_metadata: bool = True
    dry_run: bool = False


class LoraMergeRequest(BaseModel):
    lora_a: str
    lora_b: str
    weight_a: float = Field(default=0.5, ge=-2.0, le=2.0)
    weight_b: float = Field(default=0.5, ge=-2.0, le=2.0)
    output_name: str = ""
    precision: str = Field(default="fp16")
    save_metadata: bool = True


class LoraExtractRequest(BaseModel):
    finetuned_path: str
    base_path: str
    output_name: str = ""
    rank: int = Field(default=16, ge=1, le=256)
    conv_rank: int = Field(default=8, ge=1, le=128)
    clamp: float = Field(default=0.99, ge=0.0, le=1.0)
    include_text_encoders: bool = True
    precision: str = Field(default="fp16")


class SaveActiveRequest(BaseModel):
    checkpoint_path: str
    override_paths: list[str] = Field(default_factory=list)
    output_name: str = ""
    precision: str = Field(default="auto")  # auto | fp16 | bf16 | fp32
    dry_run: bool = False


class InspectRequest(BaseModel):
    path: str


class ClearMetadataRequest(BaseModel):
    path: str
    output_name: str = ""


class PresetSaveRequest(BaseModel):
    name: str
    method: str = "weighted_sum"
    alpha: float = 0.5
    slider_mode: str = "easy"
    easy_weights: dict[str, float] = Field(default_factory=dict)
    block_weights: dict[str, float] = Field(default_factory=dict)
    text_encoder_weight: Optional[float] = None
    density: float = 0.5
    epsilon: float = 0.1
    gamma: float = 0.01
    nuslerp_rowwise: bool = False
    norm_clamp: bool = False


# ---------------------------------------------------------------------------
# Helper: Resolve Forge Checkpoint Title / Module Name to Disk Path
# ---------------------------------------------------------------------------

def _resolve_checkpoint_name_to_path(title: str) -> Optional[Path]:
    if not title:
        return None
    # Strip Forge hash suffix e.g. "RealTastic_Pro_V2.safetensors [abc12345]"
    clean = title.split(" [", 1)[0].strip()
    ckpt_dir = get_paths()["checkpoints"]
    cand = ckpt_dir / clean
    if cand.is_file():
        return cand
    # Try matching stem or filename recursively
    stem = Path(clean).stem.lower()
    name_low = Path(clean).name.lower()
    for f in ckpt_dir.rglob("*.safetensors"):
        if f.name.lower() == name_low or f.stem.lower() == stem:
            return f
    return None


def _resolve_module_name_to_path(name: str) -> Optional[Path]:
    if not name or name.lower() in {"automatic", "none", "use same choices"}:
        return None
    p = Path(name)
    if p.is_file():
        try:
            return resolve_allowed_model_path(str(p))
        except Exception:
            pass
    paths = get_paths()
    target_name = p.name.lower()
    target_stem = p.stem.lower()
    for folder in (paths["vae"], paths["text_encoder"]):
        direct = folder / name
        if direct.is_file():
            return direct
        for f in folder.rglob("*.safetensors"):
            if f.name.lower() == target_name or f.stem.lower() == target_stem:
                return f
    return None


# ---------------------------------------------------------------------------
# Catalog, Models & Active Model Endpoints
# ---------------------------------------------------------------------------

@router.get("/api/merge/methods")
def api_merge_methods() -> dict[str, Any]:
    return get_catalog_payload()


@router.get("/api/merge/blocks")
def api_merge_blocks() -> dict[str, Any]:
    cat = get_catalog_payload()
    return {"blocks": cat["blocks"], "easy_groups": cat["easy_groups"]}


@router.get("/api/merge/models")
def api_merge_models() -> dict[str, Any]:
    return list_merge_models()


@router.get("/api/forge/modules")
async def api_forge_modules() -> dict[str, Any]:
    """List local VAE & Text Encoder modules with auto-detected roles (VAE, CLIP-L, CLIP-G) plus Forge VAEs."""
    local_modules = list_all_override_modules()
    seen_names = {m["filename"].lower() for m in local_modules}
    online = True
    try:
        raw = await forge_request("GET", "/sdapi/v1/sd-vae", timeout=10.0)
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("model_name") or item.get("name") or "").strip()
                fname = Path(str(item.get("filename") or name)).name
                if name and name.lower() not in {"automatic", "none"} and fname.lower() not in seen_names:
                    local_modules.append({
                        "name": name,
                        "filename": fname or name,
                        "path": str(item.get("filename") or ""),
                        "size_bytes": 0,
                        "kind": "vae",
                        "source_dir": "forge",
                        "role": "vae",
                        "role_label": "VAE (Forge)",
                    })
                    seen_names.add(fname.lower())
    except ForgeOfflineError:
        online = False

    return {"online": online, "modules": local_modules}


@router.get("/api/merge/active-model")
async def api_merge_active_model() -> dict[str, Any]:
    """Resolve currently active checkpoint + active VAE/TE overrides from Plinth Native & Generate selections."""
    from app.services.native_engine import native_engine

    selected_engine = native_engine.get_selected_engine()
    forge_online = False
    forge_ckpt: Optional[str] = None
    forge_mods: list[str] = []

    if selected_engine == "forge":
        try:
            opts = await forge_request("GET", "/sdapi/v1/options", timeout=3.0)
            forge_online = True
            if isinstance(opts, dict):
                forge_ckpt = str(opts.get("sd_model_checkpoint") or "").strip() or None
                raw_mods = opts.get("forge_additional_modules") or []
                if isinstance(raw_mods, list):
                    forge_mods = [str(m).strip() for m in raw_mods if str(m).strip()]
                sd_vae = str(opts.get("sd_vae") or "").strip()
                if sd_vae and sd_vae.lower() not in {"automatic", "none"} and sd_vae not in forge_mods:
                    forge_mods.insert(0, sd_vae)
        except ForgeOfflineError:
            forge_online = False
    native_st = native_engine.get_status()
    gen_state = get_recorded_generate_state()

    native_ckpt = native_st.get("loaded_checkpoint")
    native_mods: list[str] = []
    if native_st.get("loaded_vae"):
        native_mods.append(str(native_st["loaded_vae"]))
    for mp in native_st.get("loaded_modules") or []:
        if str(mp) not in native_mods:
            native_mods.append(str(mp))

    if selected_engine == "native" or (native_ckpt and not forge_ckpt):
        effective_ckpt_name = native_ckpt or gen_state.get("checkpoint") or forge_ckpt
        effective_mod_names = native_mods or gen_state.get("modules") or forge_mods
    else:
        effective_ckpt_name = gen_state.get("checkpoint") or forge_ckpt or native_ckpt
        effective_mod_names = gen_state.get("modules") or forge_mods or native_mods

    ckpt_path = _resolve_checkpoint_name_to_path(effective_ckpt_name or "")
    resolved_mods: list[dict[str, Any]] = []
    unresolved_mods: list[str] = []

    for mname in effective_mod_names:
        mp = _resolve_module_name_to_path(mname)
        if mp:
            try:
                role_info = detect_module_role(mp)
            except Exception:
                role_info = {"role": "unknown", "label": "Unknown"}
            resolved_mods.append({
                "name": mname,
                "filename": mp.name,
                "path": str(mp),
                "role": role_info.get("role", "unknown"),
                "role_label": role_info.get("label", "Unknown"),
            })
        else:
            unresolved_mods.append(mname)

    return {
        "engine": selected_engine,
        "forge_online": forge_online,
        "native_loaded": bool(native_ckpt),
        "has_active_model": ckpt_path is not None,
        "checkpoint_name": effective_ckpt_name,
        "checkpoint_path": str(ckpt_path) if ckpt_path else None,
        "overrides": resolved_mods,
        "unresolved_overrides": unresolved_mods,
    }


# ---------------------------------------------------------------------------
# Inspect & Clear Metadata
# ---------------------------------------------------------------------------

@router.post("/api/merge/inspect")
def api_merge_inspect(body: InspectRequest) -> dict[str, Any]:
    try:
        resolved = resolve_allowed_model_path(body.path)
        return inspect_safetensors(resolved)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/merge/clear-metadata")
def api_merge_clear_metadata(body: ClearMetadataRequest) -> dict[str, Any]:
    try:
        src = resolve_allowed_model_path(body.path)
        paths = get_paths()
        folder_key = "loras" if paths["loras"].resolve() in src.parents else "checkpoints"
        default_stem = f"{src.stem}_clean"
        dst = resolve_output_path(folder_key, body.output_name, default_stem, [src])
        return clear_safetensors_metadata(src, dst)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Checkpoint Merge Preflight & Run
# ---------------------------------------------------------------------------

def _prepare_checkpoint_merge_cfg(body: CheckpointMergeRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    if body.method not in MERGE_METHODS_BY_ID:
        raise ValueError(f"Unknown merge method: {body.method}")
    method_meta = MERGE_METHODS_BY_ID[body.method]

    model_a = resolve_allowed_model_path(body.model_a)
    donors_raw = list(body.donors)
    if not donors_raw and body.model_b:
        donors_raw = [DonorSpec(path=body.model_b, weight=1.0)]
    if not donors_raw:
        raise ValueError("Model B (at least one donor) is required.")
    if len(donors_raw) > 4:
        raise ValueError("At most 4 donor models are supported.")

    donors_resolved: list[dict[str, Any]] = []
    input_paths: list[Path] = [model_a]
    for d in donors_raw:
        dp = resolve_allowed_model_path(d.path)
        input_paths.append(dp)
        donors_resolved.append({"path": str(dp), "weight": float(d.weight)})

    model_c: Optional[Path] = None
    if body.model_c:
        model_c = resolve_allowed_model_path(body.model_c)
        input_paths.append(model_c)
    elif method_meta["requires_model_c"]:
        raise ValueError(f"{method_meta['name']} requires Model C (reference base model).")

    vae_p: Optional[Path] = None
    if body.vae_path:
        vae_p = resolve_allowed_model_path(body.vae_path)
        input_paths.append(vae_p)

    insp_a = inspect_safetensors(model_a)
    warnings: list[str] = []
    if insp_a["architecture"] not in ("sdxl", "sd15"):
        raise ValueError(f"Unsupported base checkpoint architecture: {insp_a['architecture']} (SDXL/Pony and SD 1.5 are supported).")
    if insp_a["quantized_keys"] > 0:
        raise ValueError("Quantized checkpoints (bitsandbytes/GPTQ/AWQ) cannot be merged.")

    for d in donors_resolved:
        insp_d = inspect_safetensors(Path(d["path"]))
        if insp_d["architecture"] != insp_a["architecture"]:
            raise ValueError(
                f"Architecture mismatch: Model A is {insp_a['architecture'].upper()}, "
                f"but donor '{Path(d['path']).name}' is {insp_d['architecture'].upper()}."
            )

    if insp_a["architecture"] == "sd15" and body.slider_mode != "global":
        warnings.append("SD 1.5 detected: per-block SDXL sliders are disabled; global Alpha will be applied.")

    default_stem = f"{model_a.stem}_{body.method}_{int(round(body.alpha * 100))}"
    output_path = resolve_output_path("checkpoints", body.output_name, default_stem, input_paths)

    # Free disk check
    free_bytes = shutil.disk_usage(output_path.parent).free
    est_bytes = insp_a["file_size_bytes"]
    if body.precision == "fp32" and insp_a["dominant_dtype"] in ("F16", "BF16"):
        est_bytes *= 2
    if free_bytes < est_bytes * 1.05:
        warnings.append(
            f"Low disk space: need ~{est_bytes / (1024**3):.2f} GB, free {free_bytes / (1024**3):.2f} GB."
        )

    cfg = {
        "method": body.method,
        "model_a": str(model_a),
        "donors": donors_resolved,
        "model_c": str(model_c) if model_c else None,
        "vae_path": str(vae_p) if vae_p else None,
        "output_path": str(output_path),
        "alpha": float(body.alpha),
        "slider_mode": "global" if insp_a["architecture"] == "sd15" else body.slider_mode,
        "easy_weights": body.easy_weights,
        "block_weights": body.block_weights,
        "text_encoder_weight": body.text_encoder_weight,
        "density": float(body.density),
        "epsilon": float(body.epsilon),
        "gamma": float(body.gamma),
        "nuslerp_rowwise": bool(body.nuslerp_rowwise),
        "norm_clamp": bool(body.norm_clamp),
        "precision": body.precision,
        "save_metadata": bool(body.save_metadata),
        "seed": int(body.seed),
    }
    preflight = {
        "ok": True,
        "architecture": insp_a["architecture"],
        "supports_block_sliders": insp_a["supports_block_sliders"],
        "output_path": str(output_path),
        "output_filename": output_path.name,
        "estimated_output_bytes": est_bytes,
        "free_disk_bytes": free_bytes,
        "warnings": warnings,
    }
    return cfg, preflight


@router.post("/api/merge/preflight")
def api_merge_preflight(body: CheckpointMergeRequest) -> dict[str, Any]:
    try:
        _, preflight = _prepare_checkpoint_merge_cfg(body)
        return preflight
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/merge/run")
def api_merge_run(body: CheckpointMergeRequest) -> dict[str, Any]:
    try:
        cfg, _ = _prepare_checkpoint_merge_cfg(body)
        return merge_job_manager.start("checkpoint_merge", cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# LoRA Bake-in, LoRA Merge, LoRA Extract, Save Current Active Model
# ---------------------------------------------------------------------------

@router.post("/api/merge/bake")
def api_merge_bake(body: LoraBakeRequest) -> dict[str, Any]:
    try:
        ckpt = resolve_allowed_model_path(body.checkpoint_path)
        lora = resolve_allowed_model_path(body.lora_path)
        vae_p = resolve_allowed_model_path(body.vae_path) if body.vae_path else None
        default_stem = f"{ckpt.stem}__{lora.stem}"
        output_path = None if body.dry_run else resolve_output_path(
            "checkpoints", body.output_name, default_stem, [p for p in (ckpt, lora, vae_p) if p]
        )
        cfg = {
            "operation": "lora_bake",
            "checkpoint_path": str(ckpt),
            "lora_path": str(lora),
            "vae_path": str(vae_p) if vae_p else None,
            "output_path": str(output_path) if output_path else None,
            "strength": float(body.strength),
            "slider_mode": body.slider_mode,
            "easy_weights": body.easy_weights,
            "block_weights": body.block_weights,
            "text_encoder_weight": body.text_encoder_weight,
            "precision": body.precision,
            "save_metadata": bool(body.save_metadata),
            "dry_run": bool(body.dry_run),
        }
        if body.dry_run:
            return run_worker_sync(cfg)
        return merge_job_manager.start("lora_bake", cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/merge/lora-merge")
def api_merge_lora_merge(body: LoraMergeRequest) -> dict[str, Any]:
    try:
        la = resolve_allowed_model_path(body.lora_a)
        lb = resolve_allowed_model_path(body.lora_b)
        default_stem = f"{la.stem}_x_{lb.stem}"
        output_path = resolve_output_path("loras", body.output_name, default_stem, [la, lb])
        cfg = {
            "lora_a": str(la),
            "lora_b": str(lb),
            "weight_a": float(body.weight_a),
            "weight_b": float(body.weight_b),
            "output_path": str(output_path),
            "precision": body.precision,
            "save_metadata": bool(body.save_metadata),
        }
        return merge_job_manager.start("lora_merge", cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/merge/extract")
def api_merge_extract(body: LoraExtractRequest) -> dict[str, Any]:
    try:
        ft = resolve_allowed_model_path(body.finetuned_path)
        base = resolve_allowed_model_path(body.base_path)
        default_stem = f"{ft.stem}_minus_{base.stem}_r{body.rank}"
        output_path = resolve_output_path("loras", body.output_name, default_stem, [ft, base])
        cfg = {
            "finetuned_path": str(ft),
            "base_path": str(base),
            "output_path": str(output_path),
            "rank": int(body.rank),
            "conv_rank": int(body.conv_rank),
            "clamp": float(body.clamp),
            "include_text_encoders": bool(body.include_text_encoders),
            "precision": body.precision,
        }
        return merge_job_manager.start("lora_extract", cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/merge/save-active")
def api_merge_save_active(body: SaveActiveRequest) -> dict[str, Any]:
    try:
        ckpt = resolve_allowed_model_path(body.checkpoint_path)
        overrides = [resolve_allowed_model_path(p) for p in body.override_paths if p]
        suffix = "_".join(p.stem[:18] for p in overrides) if overrides else "copy"
        default_stem = f"{ckpt.stem}__with_{suffix}"
        output_path = None if body.dry_run else resolve_output_path(
            "checkpoints", body.output_name, default_stem, [ckpt, *overrides]
        )
        cfg = {
            "operation": "save_active",
            "checkpoint_path": str(ckpt),
            "override_paths": [str(p) for p in overrides],
            "output_path": str(output_path) if output_path else None,
            "precision": body.precision,
            "dry_run": bool(body.dry_run),
        }
        if body.dry_run:
            return run_worker_sync(cfg)
        return merge_job_manager.start("save_active", cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Shared Jobs & Presets Endpoints
# ---------------------------------------------------------------------------

@router.get("/api/jobs")
def api_jobs_list(active: bool = False, kind: Optional[str] = None) -> dict[str, Any]:
    return {"jobs": merge_job_manager.list(active_only=active, kind=kind)}


@router.get("/api/jobs/{job_id}")
def api_jobs_get(job_id: str) -> dict[str, Any]:
    job = merge_job_manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job


@router.post("/api/jobs/{job_id}/cancel")
def api_jobs_cancel(job_id: str) -> dict[str, Any]:
    job = merge_job_manager.cancel(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job


@router.get("/api/merge/presets")
def api_merge_presets_list() -> dict[str, Any]:
    return {"presets": list_presets()}


@router.post("/api/merge/presets")
def api_merge_presets_save(body: PresetSaveRequest) -> dict[str, Any]:
    try:
        return save_preset(body.name, body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/merge/presets/{name}")
def api_merge_presets_delete(name: str) -> dict[str, Any]:
    try:
        deleted = delete_preset(name)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Preset not found: {name}")
        return {"ok": True, "deleted": name}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
