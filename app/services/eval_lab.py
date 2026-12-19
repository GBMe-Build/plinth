"""LoRA Evaluation Lab: Epoch x Weight Matrix and Prompt Stress-Test job orchestration.

Works in both Plinth Native mode (zero checkpoint reloads via instant LoRA hot-swapping)
and Forge Neo mode. Saves every cell into the persistent gallery and composes a labeled
comparison grid PNG via Pillow.
"""

from __future__ import annotations

import asyncio
import base64
import io
import random
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from PIL import Image, ImageDraw

from app.services.forge_proxy import forge_request
from app.services.gallery_store import gallery_store
from app.services.native_engine import native_engine
from app.services.native_prompt import format_prompt_with_loras

DEFAULT_STRESS_PROMPTS = [
    {
        "label": "Close-up Portrait",
        "prompt": "close-up portrait, looking at camera, natural soft window lighting, shallow depth of field, sharp focus on eyes, realistic skin texture",
    },
    {
        "label": "3/4 Shot Outdoors",
        "prompt": "three-quarter shot, candid outdoor street scene, golden hour sunlight, natural pose, relaxed expression, DSLR 85mm photo",
    },
    {
        "label": "Full Body",
        "prompt": "full body shot, standing in a modern loft studio, natural posture, balanced lighting, realistic proportions, sharp details",
    },
    {
        "label": "Dramatic Lighting",
        "prompt": "medium shot, dramatic chiaroscuro rim lighting, moody studio background, cinematic contrast, editorial photography",
    },
]


def _compose_labeled_grid(
    cells: list[dict[str, Any]],
    rows: int,
    cols: int,
    thumb_w: int = 384,
) -> Optional[bytes]:
    """Compose a labeled Pillow comparison grid PNG from completed cell images."""
    valid = [c for c in cells if c.get("image_bytes")]
    if not valid or rows <= 0 or cols <= 0:
        return None

    first = Image.open(io.BytesIO(valid[0]["image_bytes"])).convert("RGB")
    aspect = first.height / max(1, first.width)
    thumb_h = max(128, int(round(thumb_w * aspect)))
    header_h = 32
    pad = 12

    canvas_w = pad + cols * (thumb_w + pad)
    canvas_h = pad + rows * (thumb_h + header_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (247, 245, 240))
    draw = ImageDraw.Draw(canvas)

    by_rc = {(int(c["row"]), int(c["col"])): c for c in valid}
    for r in range(rows):
        for c in range(cols):
            x = pad + c * (thumb_w + pad)
            y = pad + r * (thumb_h + header_h + pad)
            cell = by_rc.get((r, c))
            if not cell:
                draw.rectangle((x, y, x + thumb_w, y + thumb_h + header_h), outline=(210, 205, 198), width=1)
                continue
            label = str(cell.get("cell_label") or "")
            draw.rectangle((x, y, x + thumb_w, y + header_h), fill=(26, 26, 29))
            draw.text((x + 10, y + 9), label[:48], fill=(247, 245, 240))
            im = Image.open(io.BytesIO(cell["image_bytes"])).convert("RGB")
            im = im.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x, y + header_h))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


class EvalLabManager:
    """Runs Epoch x Weight Matrix and Prompt Stress-Test jobs with live cell progress and cancel."""

    def __init__(self, generate_fn: Optional[Callable[[str, dict[str, Any]], dict[str, Any]]] = None) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._generate_fn = generate_fn

    def _run_single_cell(self, engine: str, payload: dict[str, Any]) -> tuple[bytes, int, str]:
        """Run one cell generation via custom hook, Plinth Native, or Forge Neo."""
        if self._generate_fn is not None:
            res = self._generate_fn(engine, payload)
            b64 = res["images"][0]
            if "," in b64 and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            used_seed = int(res.get("seed", payload.get("seed", 0)))
            info = (res.get("infotexts") or [""])[0] if isinstance(res.get("infotexts"), list) else ""
            return base64.b64decode(b64), used_seed, info

        if engine == "native":
            res = native_engine.txt2img(payload)
            b64 = res["images"][0]
            used_seed = int(res.get("seed", payload.get("seed", 0)))
            info = (res.get("infotexts") or [""])[0] if isinstance(res.get("infotexts"), list) else ""
            return base64.b64decode(b64), used_seed, info

        # Forge Neo mode
        forge_payload = {
            "prompt": format_prompt_with_loras(payload.get("prompt", ""), payload.get("loras") or []),
            "negative_prompt": payload.get("negative_prompt", ""),
            "sampler_name": payload.get("sampler_name", "Euler a"),
            "scheduler": payload.get("scheduler", "Karras"),
            "steps": int(payload.get("steps", 28)),
            "cfg_scale": float(payload.get("cfg_scale", 6.5)),
            "width": int(payload.get("width", 832)),
            "height": int(payload.get("height", 1152)),
            "seed": int(payload.get("seed", 0)),
            "n_iter": 1,
            "batch_size": 1,
            "enable_hr": bool(payload.get("enable_hr", False)),
            "hr_scale": float(payload.get("hr_scale", 1.5)),
            "hr_upscaler": payload.get("hr_upscaler", "None"),
            "hr_second_pass_steps": int(payload.get("hr_second_pass_steps", 0)),
            "denoising_strength": float(payload.get("denoising_strength", 0.35)),
        }
        res = asyncio.run(forge_request("POST", "/sdapi/v1/txt2img", json_body=forge_payload, timeout=300.0))
        b64 = res["images"][0]
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        used_seed = int(payload.get("seed", 0))
        return base64.b64decode(b64), used_seed, ""

    def start_epoch_weight_grid(self, cfg: dict[str, Any]) -> dict[str, Any]:
        epochs = [e for e in (cfg.get("epochs") or []) if isinstance(e, dict) and e.get("name")]
        weights = [float(w) for w in (cfg.get("weights") or [0.6, 0.8, 1.0])]
        if not epochs:
            raise ValueError("Select at least 1 LoRA epoch for the Epoch x Weight Matrix.")
        if len(epochs) > 6:
            raise ValueError("Select at most 6 LoRA epochs per grid.")
        if not weights or len(weights) > 6:
            raise ValueError("Provide between 1 and 6 LoRA weights.")

        seed = int(cfg.get("seed", -1))
        if seed < 0:
            seed = random.randint(1, 2**31 - 1)
        engine = str(cfg.get("engine") or native_engine.get_selected_engine()).lower()
        if engine not in ("native", "forge"):
            engine = "native"

        job_id = f"eval_{uuid.uuid4().hex[:10]}"
        total_cells = len(epochs) * len(weights)
        cancel_ev = threading.Event()

        job: dict[str, Any] = {
            "id": job_id,
            "kind": "epoch_weight_grid",
            "status": "running",
            "engine": engine,
            "seed": seed,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "rows": len(epochs),
            "cols": len(weights),
            "row_labels": [str(e.get("label") or e["name"]) for e in epochs],
            "col_labels": [f"{w:g}" for w in weights],
            "completed_cells": 0,
            "total_cells": total_cells,
            "percent": 0.0,
            "current_label": "",
            "cells": [],
            "grid_image_url": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_flags[job_id] = cancel_ev

        def _worker() -> None:
            raw_cells_for_grid: list[dict[str, Any]] = []
            try:
                idx = 0
                for r, ep in enumerate(epochs):
                    for c, w in enumerate(weights):
                        if cancel_ev.is_set():
                            with self._lock:
                                job["status"] = "cancelled"
                            return
                        cell_label = f"{ep.get('label') or ep['name']} @ {w:g}"
                        with self._lock:
                            job["current_label"] = cell_label

                        lora_entry = {"name": ep["name"], "weight": w}
                        if ep.get("path"):
                            lora_entry["path"] = ep["path"]

                        cell_payload = {
                            "checkpoint": cfg.get("checkpoint", ""),
                            "vae": cfg.get("vae", ""),
                            "modules": cfg.get("modules") or [],
                            "prompt": cfg.get("prompt", ""),
                            "negative_prompt": cfg.get("negative_prompt", ""),
                            "loras": [lora_entry],
                            "sampler_name": cfg.get("sampler_name", "Euler a"),
                            "scheduler": cfg.get("scheduler", "Karras"),
                            "steps": int(cfg.get("steps", 28)),
                            "cfg_scale": float(cfg.get("cfg_scale", 6.5)),
                            "clip_skip": int(cfg.get("clip_skip", 2)),
                            "width": int(cfg.get("width", 832)),
                            "height": int(cfg.get("height", 1152)),
                            "seed": seed,
                            "n_iter": 1,
                            "enable_hr": bool(cfg.get("enable_hr", False)),
                            "hr_scale": float(cfg.get("hr_scale", 1.5)),
                            "hr_upscaler": cfg.get("hr_upscaler", "Latent"),
                            "hr_second_pass_steps": int(cfg.get("hr_second_pass_steps", 0)),
                            "denoising_strength": float(cfg.get("denoising_strength", 0.35)),
                            "hr_cfg": float(cfg.get("hr_cfg", 0) or 0),
                            "enable_face_detailer": bool(cfg.get("enable_face_detailer", False)),
                        }
                        img_bytes, used_seed, params_text = self._run_single_cell(engine, cell_payload)
                        saved = gallery_store.save_item(
                            image_bytes=img_bytes,
                            recipe={**cell_payload, "seed": used_seed},
                            engine=engine,
                            label=f"Grid · {cell_label}",
                            parameters_text=params_text,
                        )
                        cell_info = {
                            "row": r,
                            "col": c,
                            "epoch_name": ep["name"],
                            "epoch_label": str(ep.get("label") or ep["name"]),
                            "weight": w,
                            "cell_label": cell_label,
                            "seed": used_seed,
                            "gallery_id": saved["id"],
                            "url": saved["url"],
                            "filename": saved["filename"],
                        }
                        raw_cells_for_grid.append({**cell_info, "image_bytes": img_bytes})
                        idx += 1
                        with self._lock:
                            job["cells"].append(cell_info)
                            job["completed_cells"] = idx
                            job["percent"] = round((idx / max(1, total_cells)) * 100.0, 1)

                grid_bytes = _compose_labeled_grid(raw_cells_for_grid, len(epochs), len(weights))
                if grid_bytes:
                    saved_grid = gallery_store.save_item(
                        image_bytes=grid_bytes,
                        recipe={
                            "checkpoint": cfg.get("checkpoint", ""),
                            "prompt": cfg.get("prompt", ""),
                            "seed": seed,
                            "width": int(cfg.get("width", 832)),
                            "height": int(cfg.get("height", 1152)),
                        },
                        engine=engine,
                        label=f"Epoch x Weight Grid ({len(epochs)}x{len(weights)})",
                    )
                    with self._lock:
                        job["grid_image_url"] = saved_grid["url"]
                        job["grid_gallery_id"] = saved_grid["id"]

                with self._lock:
                    job["status"] = "completed"
                    job["percent"] = 100.0
                    job["current_label"] = "Done"
            except InterruptedError:
                with self._lock:
                    job["status"] = "cancelled"
            except Exception as exc:
                with self._lock:
                    job["status"] = "failed"
                    job["error"] = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return self.get_job(job_id) or job

    def start_prompt_stress_test(self, cfg: dict[str, Any]) -> dict[str, Any]:
        prompts = [p for p in (cfg.get("prompts") or DEFAULT_STRESS_PROMPTS) if isinstance(p, dict) and str(p.get("prompt") or "").strip()]
        if not prompts:
            raise ValueError("Provide at least 1 prompt for the Stress-Test.")
        if len(prompts) > 8:
            raise ValueError("Provide at most 8 prompts per Stress-Test.")

        seed = int(cfg.get("seed", -1))
        if seed < 0:
            seed = random.randint(1, 2**31 - 1)
        engine = str(cfg.get("engine") or native_engine.get_selected_engine()).lower()
        if engine not in ("native", "forge"):
            engine = "native"

        lora_name = str(cfg.get("lora_name") or "").strip()
        lora_weight = float(cfg.get("lora_weight", 0.8))
        lora_path = str(cfg.get("lora_path") or "").strip()
        trigger_prefix = str(cfg.get("trigger_prefix") or "").strip()

        job_id = f"stress_{uuid.uuid4().hex[:10]}"
        cancel_ev = threading.Event()
        job: dict[str, Any] = {
            "id": job_id,
            "kind": "prompt_stress_test",
            "status": "running",
            "engine": engine,
            "seed": seed,
            "lora_name": lora_name,
            "lora_weight": lora_weight,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "completed_cells": 0,
            "total_cells": len(prompts),
            "percent": 0.0,
            "current_label": "",
            "cells": [],
            "grid_image_url": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_flags[job_id] = cancel_ev

        def _worker() -> None:
            raw_cells_for_grid: list[dict[str, Any]] = []
            try:
                cols = 2 if len(prompts) > 1 else 1
                rows = (len(prompts) + cols - 1) // cols
                for i, p_item in enumerate(prompts):
                    if cancel_ev.is_set():
                        with self._lock:
                            job["status"] = "cancelled"
                        return
                    plabel = str(p_item.get("label") or f"Prompt {i + 1}")
                    ptext = str(p_item.get("prompt") or "").strip()
                    full_prompt = f"{trigger_prefix}, {ptext}" if trigger_prefix and not ptext.lower().startswith(trigger_prefix.lower()) else ptext
                    with self._lock:
                        job["current_label"] = plabel

                    loras = []
                    if lora_name:
                        entry = {"name": lora_name, "weight": lora_weight}
                        if lora_path:
                            entry["path"] = lora_path
                        loras.append(entry)

                    cell_payload = {
                        "checkpoint": cfg.get("checkpoint", ""),
                        "vae": cfg.get("vae", ""),
                        "modules": cfg.get("modules") or [],
                        "prompt": full_prompt,
                        "negative_prompt": cfg.get("negative_prompt", ""),
                        "loras": loras,
                        "sampler_name": cfg.get("sampler_name", "Euler a"),
                        "scheduler": cfg.get("scheduler", "Karras"),
                        "steps": int(cfg.get("steps", 28)),
                        "cfg_scale": float(cfg.get("cfg_scale", 6.5)),
                        "clip_skip": int(cfg.get("clip_skip", 2)),
                        "width": int(cfg.get("width", 832)),
                        "height": int(cfg.get("height", 1152)),
                        "seed": seed,
                        "n_iter": 1,
                        "enable_hr": bool(cfg.get("enable_hr", False)),
                        "hr_scale": float(cfg.get("hr_scale", 1.5)),
                        "hr_upscaler": cfg.get("hr_upscaler", "Latent"),
                        "hr_second_pass_steps": int(cfg.get("hr_second_pass_steps", 0)),
                        "denoising_strength": float(cfg.get("denoising_strength", 0.35)),
                        "hr_cfg": float(cfg.get("hr_cfg", 0) or 0),
                        "enable_face_detailer": bool(cfg.get("enable_face_detailer", False)),
                    }
                    img_bytes, used_seed, params_text = self._run_single_cell(engine, cell_payload)
                    saved = gallery_store.save_item(
                        image_bytes=img_bytes,
                        recipe={**cell_payload, "seed": used_seed},
                        engine=engine,
                        label=f"Stress · {plabel}",
                        parameters_text=params_text,
                    )
                    cell_info = {
                        "row": i // cols,
                        "col": i % cols,
                        "cell_label": plabel,
                        "prompt": full_prompt,
                        "seed": used_seed,
                        "gallery_id": saved["id"],
                        "url": saved["url"],
                        "filename": saved["filename"],
                    }
                    raw_cells_for_grid.append({**cell_info, "image_bytes": img_bytes})
                    with self._lock:
                        job["cells"].append(cell_info)
                        job["completed_cells"] = i + 1
                        job["percent"] = round(((i + 1) / max(1, len(prompts))) * 100.0, 1)

                grid_bytes = _compose_labeled_grid(raw_cells_for_grid, rows, cols)
                if grid_bytes:
                    saved_grid = gallery_store.save_item(
                        image_bytes=grid_bytes,
                        recipe={
                            "checkpoint": cfg.get("checkpoint", ""),
                            "prompt": trigger_prefix or lora_name,
                            "seed": seed,
                        },
                        engine=engine,
                        label=f"Prompt Stress-Test ({len(prompts)} prompts)",
                    )
                    with self._lock:
                        job["grid_image_url"] = saved_grid["url"]
                        job["grid_gallery_id"] = saved_grid["id"]

                with self._lock:
                    job["status"] = "completed"
                    job["percent"] = 100.0
                    job["current_label"] = "Done"
            except InterruptedError:
                with self._lock:
                    job["status"] = "cancelled"
            except Exception as exc:
                with self._lock:
                    job["status"] = "failed"
                    job["error"] = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return self.get_job(job_id) or job

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in reversed(list(self._jobs.values()))]

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None

    def cancel_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            j = self._jobs.get(job_id)
            if not j:
                return None
            if ev:
                ev.set()
            if j.get("engine") == "native":
                native_engine.interrupt()
            j["status"] = "cancelling"
            return dict(j)


eval_lab_manager = EvalLabManager()
