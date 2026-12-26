"""FastAPI routes for Phase 3: Engine Toggle, Plinth Native Generation, Persistent Gallery, and LoRA Eval Lab."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import get_paths
from app.routes_merge import record_generate_active_state
from app.services.eval_lab import DEFAULT_STRESS_PROMPTS, eval_lab_manager
from app.services.forge_proxy import ForgeOfflineError, forge_request
from app.services.gallery_store import gallery_store
from app.services.gpu_coordinator import GpuBusyError, gpu_coordinator
from app.services.native_engine import NATIVE_SAMPLERS, NATIVE_SCHEDULERS, native_engine
from app.services.native_prompt import extract_loras_and_clean_prompt
from app.services.safetensors_io import detect_module_role

router = APIRouter()


class EngineSelectRequest(BaseModel):
    engine: str


# ---------------------------------------------------------------------------
# Engine Toggle & Local Model Inventory (works even when Forge Neo is offline)
# ---------------------------------------------------------------------------

@router.get("/api/engine/status")
async def api_engine_status() -> dict[str, Any]:
    selected = native_engine.get_selected_engine()
    forge_online = False
    if selected == "forge":
        try:
            await forge_request("GET", "/sdapi/v1/sd-models", timeout=2.0)
            forge_online = True
        except (ForgeOfflineError, Exception):
            forge_online = False

    native_status = native_engine.get_status()
    return {
        "engine": selected,
        "forge_online": forge_online,
        "native": native_status,
        "gpu": gpu_coordinator.get_status(),
    }


@router.post("/api/engine/select")
def api_engine_select(body: EngineSelectRequest) -> dict[str, Any]:
    try:
        eng = native_engine.set_selected_engine(body.engine)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "engine": eng,
        "native": native_engine.get_status(),
        "gpu": gpu_coordinator.get_status(),
    }


@router.get("/api/engine/models")
def api_engine_models() -> dict[str, Any]:
    """Return local checkpoints, LoRAs, VAEs/Text Encoders, upscalers, samplers, schedulers without Forge."""
    paths = get_paths()
    modules: list[dict[str, Any]] = []
    for folder_key in ("vae", "text_encoder"):
        folder = paths[folder_key]
        if not folder.exists():
            continue
        for f in sorted(folder.rglob("*")):
            if f.is_file() and f.suffix.lower() in (".safetensors", ".pt", ".ckpt") and not f.name.startswith("."):
                try:
                    role_info = detect_module_role(f)
                except Exception:
                    role_info = {"role": "vae" if folder_key == "vae" else "unknown", "label": folder_key.upper()}
                modules.append(
                    {
                        "name": f.name,
                        "filename": f.name,
                        "path": str(f.resolve()),
                        "folder": folder_key,
                        "role": role_info.get("role", "unknown"),
                        "role_label": role_info.get("label", ""),
                    }
                )
    vaes: list[dict[str, str]] = [
        {"model_name": "Automatic", "label": "Automatic"},
        {"model_name": "None", "label": "None"},
    ]
    for m in modules:
        if m.get("folder") == "vae" or m.get("role") == "vae":
            vaes.append({"model_name": m["filename"], "label": m["filename"]})
    return {
        "checkpoints": native_engine.list_local_checkpoints(),
        "loras": native_engine.list_local_loras(),
        "vaes": vaes,
        "modules": modules,
        "upscalers": native_engine.list_local_upscalers(),
        "samplers": NATIVE_SAMPLERS,
        "schedulers": NATIVE_SCHEDULERS,
    }


@router.post("/api/engine/active-state")
def api_engine_active_state(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Record Generate's currently selected checkpoint & VAE/TE overrides for Merge -> Save Active Model."""
    ckpt = str(body.get("checkpoint") or "").strip() or None
    mods = [str(m).strip() for m in (body.get("modules") or []) if str(m).strip()]
    vae = str(body.get("vae") or "").strip()
    if vae and vae.lower() not in ("automatic", "none") and vae not in mods:
        mods.insert(0, vae)
    record_generate_active_state(checkpoint=ckpt, modules=mods)
    return {"ok": True, "checkpoint": ckpt, "modules": mods}


# ---------------------------------------------------------------------------
# Plinth Native Generation Endpoints
# ---------------------------------------------------------------------------

@router.post("/api/native/txt2img")
async def api_native_txt2img(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    ov = payload.get("override_settings") or {}
    ckpt = payload.get("checkpoint") or ov.get("sd_model_checkpoint") or ""
    mods = list(payload.get("modules") or ov.get("forge_additional_modules") or [])
    vae = payload.get("vae") or ov.get("sd_vae") or ""
    if vae and str(vae).lower() not in ("automatic", "none") and vae not in mods:
        mods.insert(0, str(vae))
    record_generate_active_state(checkpoint=ckpt or None, modules=mods)

    try:
        res = await asyncio.to_thread(native_engine.txt2img, payload)
    except GpuBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InterruptedError as exc:
        return {
            "cancelled": True,
            "images": [],
            "info": "{}",
            "parsed_info": {"cancelled": True, "engine": "native"},
            "gallery": [],
            "engine": "native",
            "message": str(exc) or "Generation cancelled.",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Plinth Native generation failed: {exc}") from exc

    images = res.get("images") or []
    all_seeds = res.get("all_seeds") or [res.get("seed", 0)]
    infotexts = res.get("infotexts") or []
    clean_prompt, merged_loras = extract_loras_and_clean_prompt(
        payload.get("prompt", ""),
        extra_loras=payload.get("loras") or [],
    )
    ckpt_name = Path(res.get("checkpoint_path") or ckpt or "").name

    gallery_entries: list[dict[str, Any]] = []
    for i, b64 in enumerate(images):
        used_seed = int(all_seeds[i]) if i < len(all_seeds) else int(all_seeds[0])
        params_text = infotexts[i] if i < len(infotexts) else ""
        img_bytes = base64.b64decode(b64)
        recipe = {
            "checkpoint": ckpt_name,
            "vae": Path(res["vae_path"]).name if res.get("vae_path") else (vae if str(vae).lower() not in ("automatic", "none") else ""),
            "modules": [Path(m).name for m in (res.get("module_paths") or mods)],
            "prompt": clean_prompt,
            "negative_prompt": payload.get("negative_prompt", ""),
            "loras": merged_loras,
            "sampler_name": payload.get("sampler_name") or "Euler a",
            "scheduler": payload.get("scheduler") or "Automatic",
            "steps": int(payload.get("steps", 28)),
            "cfg_scale": float(payload.get("cfg_scale", 6.5)),
            "clip_skip": int(payload.get("clip_skip") or ov.get("CLIP_stop_at_last_layers") or 2),
            "width": int(payload.get("width", 832)),
            "height": int(payload.get("height", 1152)),
            "seed": used_seed,
            "enable_hr": bool(payload.get("enable_hr", False)),
            "hr_scale": float(payload.get("hr_scale", 1.5)),
            "hr_upscaler": payload.get("hr_upscaler") or "Latent",
            "hr_second_pass_steps": int(payload.get("hr_second_pass_steps", 0)),
            "denoising_strength": float(payload.get("denoising_strength", 0.35)),
            "hr_cfg": float(payload.get("hr_cfg") or 0),
            "enable_face_detailer": bool(payload.get("enable_face_detailer", False)),
            "face_denoise": float(payload.get("face_denoise", 0.4)),
            "face_steps": int(payload.get("face_steps", 16)),
            "face_padding": int(payload.get("face_padding", 48)),
            "face_max_faces": int(payload.get("face_max_faces", 3)),
            "torch_compile": bool(payload.get("torch_compile", False)),
        }
        saved = gallery_store.save_item(
            image_bytes=img_bytes,
            recipe=recipe,
            engine="native",
            label="Hires Fix" if recipe["enable_hr"] else "Generated",
            parameters_text=params_text,
        )
        gallery_entries.append(
            {
                "id": saved["id"],
                "filename": saved["filename"],
                "url": saved["url"],
                "thumb_url": saved.get("thumb_url") or f"/api/gallery/thumb/{saved['filename']}",
                "width": saved["width"],
                "height": saved["height"],
                "seed": used_seed,
            }
        )

    parsed_info = {
        "seed": all_seeds[0] if all_seeds else 0,
        "all_seeds": all_seeds,
        "infotexts": infotexts,
        "engine": "native",
        "notes": res.get("notes") or [],
    }
    return {
        "images": images,
        "info": json.dumps(parsed_info),
        "parsed_info": parsed_info,
        "gallery": gallery_entries,
        "engine": "native",
    }


@router.post("/api/native/hires-fix")
async def api_native_hires_fix(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    if not body.get("image_b64"):
        raise HTTPException(status_code=400, detail="image_b64 is required for Hires Fix.")
    try:
        res = await asyncio.to_thread(native_engine.hires_fix, body)
    except GpuBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except InterruptedError as exc:
        return {
            "cancelled": True,
            "images": [],
            "info": "{}",
            "parsed_info": {"cancelled": True, "engine": "native"},
            "gallery": [],
            "engine": "native",
            "message": str(exc) or "Hires Fix cancelled.",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Plinth Native Hires Fix failed: {exc}") from exc

    images = res.get("images") or []
    used_seed = int(res.get("seed", body.get("seed", 0)))
    infotexts = res.get("infotexts") or []
    clean_prompt, merged_loras = extract_loras_and_clean_prompt(
        body.get("prompt", ""),
        extra_loras=body.get("loras") or [],
    )
    ckpt_name = Path(res.get("checkpoint_path") or body.get("checkpoint") or "").name

    gallery_entries: list[dict[str, Any]] = []
    for i, b64 in enumerate(images):
        img_bytes = base64.b64decode(b64)
        recipe = {
            "checkpoint": ckpt_name,
            "vae": Path(res["vae_path"]).name if res.get("vae_path") else "",
            "modules": [Path(m).name for m in (res.get("module_paths") or [])],
            "prompt": clean_prompt,
            "negative_prompt": body.get("negative_prompt", ""),
            "loras": merged_loras,
            "sampler_name": body.get("sampler_name") or "Euler a",
            "scheduler": body.get("scheduler") or "Automatic",
            "steps": int(body.get("steps", 28)),
            "cfg_scale": float(body.get("cfg_scale", 6.5)),
            "clip_skip": int(body.get("clip_skip", 2)),
            "width": int(res.get("target_width") or body.get("width", 832)),
            "height": int(res.get("target_height") or body.get("height", 1152)),
            "seed": used_seed,
            "enable_hr": True,
            "hr_scale": float(body.get("hr_scale", 1.5)),
            "hr_upscaler": body.get("hr_upscaler") or "Latent",
            "hr_second_pass_steps": int(body.get("hr_second_pass_steps", 0)),
            "denoising_strength": float(body.get("denoising_strength", 0.35)),
            "hr_cfg": float(body.get("hr_cfg") or 0),
        }
        saved = gallery_store.save_item(
            image_bytes=img_bytes,
            recipe=recipe,
            engine="native",
            label="Hires Fix",
            parameters_text=infotexts[i] if i < len(infotexts) else "",
        )
        gallery_entries.append(
            {
                "id": saved["id"],
                "filename": saved["filename"],
                "url": saved["url"],
                "width": saved["width"],
                "height": saved["height"],
                "seed": used_seed,
            }
        )

    parsed_info = {
        "seed": used_seed,
        "all_seeds": [used_seed],
        "infotexts": infotexts,
        "engine": "native",
        "notes": res.get("notes") or [],
    }
    return {
        "images": images,
        "info": json.dumps(parsed_info),
        "parsed_info": parsed_info,
        "gallery": gallery_entries,
        "target_width": res.get("target_width"),
        "target_height": res.get("target_height"),
        "engine": "native",
    }


@router.get("/api/native/progress")
def api_native_progress() -> dict[str, Any]:
    prog = native_engine.get_progress()
    return {
        **prog,
        "progress": round(float(prog.get("percent", 0.0)) / 100.0, 4),
        "state": {
            "sampling_step": prog.get("current_step", 0),
            "sampling_steps": prog.get("total_steps", 0),
            "job": prog.get("phase", ""),
        },
        "current_image": prog.get("preview"),
    }


@router.post("/api/native/interrupt")
def api_native_interrupt() -> dict[str, Any]:
    return native_engine.interrupt()


@router.post("/api/native/unload")
def api_native_unload() -> dict[str, Any]:
    return native_engine.unload_and_stop()


# ---------------------------------------------------------------------------
# Persistent Searchable Gallery Endpoints
# ---------------------------------------------------------------------------

@router.get("/api/gallery")
def api_gallery_list(
    q: str = "",
    lora: str = "",
    checkpoint: str = "",
    engine: str = "",
    seed: Optional[int] = None,
    limit: int = 48,
    offset: int = 0,
) -> dict[str, Any]:
    return gallery_store.list_items(
        q=q,
        lora=lora,
        checkpoint=checkpoint,
        engine=engine,
        seed=seed,
        limit=limit,
        offset=offset,
    )


@router.get("/api/gallery/file/{filename}")
def api_gallery_file(filename: str, download: bool = False) -> FileResponse:
    fpath = gallery_store.get_file_path(filename)
    if not fpath or not fpath.is_file():
        raise HTTPException(status_code=404, detail="Gallery image not found.")
    headers: dict[str, str] = {"Cache-Control": "public, max-age=86400"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{fpath.name}"'
    return FileResponse(fpath, media_type="image/png", headers=headers)


@router.get("/api/gallery/thumb/{filename}")
def api_gallery_thumb(filename: str) -> FileResponse:
    tpath = gallery_store.get_thumb_path(filename)
    if not tpath or not tpath.is_file():
        raise HTTPException(status_code=404, detail="Gallery thumbnail not found.")
    return FileResponse(
        tpath,
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/api/gallery/{item_id}")
def api_gallery_get(item_id: str) -> dict[str, Any]:
    item = gallery_store.get_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Gallery item not found.")
    return item


@router.delete("/api/gallery/{item_id}")
def api_gallery_delete(item_id: str) -> dict[str, Any]:
    if not gallery_store.delete_item(item_id):
        raise HTTPException(status_code=404, detail="Gallery item not found.")
    return {"ok": True, "id": item_id}


# ---------------------------------------------------------------------------
# LoRA Evaluation Lab Endpoints
# ---------------------------------------------------------------------------

@router.get("/api/eval/defaults")
def api_eval_defaults() -> dict[str, Any]:
    return {"stress_prompts": DEFAULT_STRESS_PROMPTS}


@router.post("/api/eval/grid")
def api_eval_grid(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        return eval_lab_manager.start_epoch_weight_grid(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GpuBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/eval/stress-test")
def api_eval_stress_test(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        return eval_lab_manager.start_prompt_stress_test(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GpuBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/api/eval/jobs")
def api_eval_jobs_list() -> dict[str, Any]:
    return {"jobs": eval_lab_manager.list_jobs()}


@router.get("/api/eval/jobs/{job_id}")
def api_eval_jobs_get(job_id: str) -> dict[str, Any]:
    job = eval_lab_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Eval job not found.")
    return job


@router.post("/api/eval/jobs/{job_id}/cancel")
def api_eval_jobs_cancel(job_id: str) -> dict[str, Any]:
    job = eval_lab_manager.cancel_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Eval job not found.")
    return job
