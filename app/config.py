"""Configuration and default constants for Plinth."""

from __future__ import annotations

import os
from pathlib import Path

APP_TITLE = "Plinth"
APP_VERSION = "1.0.0"

DEFAULT_CHECKPOINT = {
    "name": "RealTastic Pro v2.0",
    "version_id": "3522815",
    "file_id": "3441677",
    "filename": "RealTastic_Pro_V2.safetensors",
    "model_family": "sdxl",
    "baked_vae": True,
    "default_width": 832,
    "default_height": 1152,
    "default_sampler": "euler_a",
    "default_steps": 24,
    "default_cfg": 4.5,
}

SDXL_FP16_FIX_VAE = {
    "name": "SDXL FP16-Fix VAE",
    "url": "https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/sdxl_vae.safetensors",
    "filename": "sdxl_vae.safetensors",
}

JOYCAPTION_MODEL_ID = "fancyfeast/llama-joycaption-beta-one-hf-llava"

RESOLUTION_PRESETS = [
    {"label": "Portrait (SDXL)", "width": 832, "height": 1152},
    {"label": "Square (SDXL)", "width": 1024, "height": 1024},
    {"label": "Landscape (SDXL)", "width": 1152, "height": 832},
    {"label": "Portrait (3:4)", "width": 896, "height": 1152},
    {"label": "Landscape (4:3)", "width": 1152, "height": 896},
]

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def get_workspace_root() -> Path:
    """Return the active workspace root directory."""
    env_root = os.environ.get("STUDIO_WORKSPACE_ROOT")
    if env_root:
        return Path(env_root)
    ws = Path("/workspace")
    if ws.exists() and os.access(ws, os.W_OK):
        return ws
    return Path.cwd() / "data"


def get_paths() -> dict[str, Path]:
    """Return all key storage directories, creating them if needed."""
    root = get_workspace_root()
    paths = {
        "root": root,
        "models": root / "models",
        "checkpoints": root / "models" / "checkpoints",
        "vae": root / "models" / "vae",
        "text_encoder": root / "models" / "text_encoder",
        "loras": root / "models" / "loras",
        "embeddings": root / "models" / "embeddings",
        "projects": root / "lora",
        "presets": root / "plinth" / "presets",
        "civitai_cache": root / "plinth" / "cache" / "civitai",
        "gallery": root / "plinth" / "gallery",
        "upscalers": root / "models" / "upscalers",
        "native_extras": root / "plinth" / "native_extras",
        "datasets": root / "plinth" / "datasets",
        "train_cache": root / "plinth" / "train_cache",
        "preferences": root / "preferences",
        "experimental": root / "experimental",
        "aux_models": root / "models" / "aux",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths
