"""GPU subprocess worker for Experimental Training.

Launched by ExperimentalLoopManager via find_native_python() with PLINTH_NATIVE_EXTRAS
on PYTHONPATH so cv2, torch, diffusers, and transformers run inside the GPU Python
environment instead of the lightweight web-server venv.

Communicates structured state/progress events back to the web server over stdout as
single-line JSON prefixed with 'PLINTH_EVENT:'.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import traceback
from pathlib import Path
from typing import Any


def emit_event(payload: dict[str, Any]) -> None:
    """Emit a single-line structured JSON event for ExperimentalLoopManager."""
    print("PLINTH_EVENT:" + json.dumps(payload, ensure_ascii=False), flush=True)


def _watch_stop_flag(stop_flag: Path, stop_event: threading.Event) -> None:
    import time

    while not stop_event.is_set():
        if stop_flag.exists():
            stop_event.set()
            return
        time.sleep(0.25)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plinth Experimental Training GPU Worker")
    parser.add_argument("--config", required=True, help="Path to worker_config.json")
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        emit_event({"event": "error", "error": f"Worker config not found: {cfg_path}"})
        return 1

    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        emit_event({"event": "error", "error": f"Could not read worker config: {exc}"})
        return 1

    try:
        from app.services.lora_key_compat import format_runtime_versions
        print(f"[experimental_worker] Runtime versions: {format_runtime_versions()}", file=sys.stderr, flush=True)
    except Exception:
        pass

    run_id = str(payload["run_id"])
    run_dir = Path(payload["run_dir"])
    cfg = dict(payload["cfg"])
    real_items = [
        {"path": Path(it["path"]), "caption": str(it.get("caption") or "")}
        for it in (payload.get("real_items") or [])
    ]
    rated_pairs = list(payload.get("rated_pairs") or [])
    aux_dir_raw = str(payload.get("aux_dir") or "").strip()
    stop_flag_raw = str(payload.get("stop_flag") or "").strip()

    stop_event = threading.Event()
    if stop_flag_raw:
        t = threading.Thread(
            target=_watch_stop_flag,
            args=(Path(stop_flag_raw), stop_event),
            daemon=True,
        )
        t.start()

    try:
        from app.services.experimental_loop import (
            AuxModelsAdapter,
            ExperimentalWorkerAdapter,
            run_experimental_loop_core,
        )

        aux = AuxModelsAdapter(aux_dir=Path(aux_dir_raw) if aux_dir_raw else None)
        adapter = ExperimentalWorkerAdapter(aux=aux)

        run_experimental_loop_core(
            run_id=run_id,
            run_dir=run_dir,
            cfg=cfg,
            real_items=real_items,
            rated_pairs=rated_pairs,
            adapter=adapter,
            stop_event=stop_event,
            emit_event=emit_event,
        )
        return 0
    except Exception as exc:
        emit_event(
            {
                "event": "error",
                "error": str(exc),
                "traceback": traceback.format_exc(limit=8),
            }
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
