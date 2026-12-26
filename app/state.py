"""In-memory session secrets and project metadata store.

SECURITY GUARANTEE:
The Civitai API key is stored strictly inside process memory in SessionSecrets.
It is NEVER written to disk, project.json, TOML files, logs, or environment files.
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import DEFAULT_CHECKPOINT, get_paths


def slugify_project_name(name: str) -> str:
    """Convert a human project name to a safe filesystem slug."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return slug or "lora_project"


def sanitize_trigger_folder(trigger: str) -> str:
    """Sanitize trigger word for Kohya's <repeats>_<trigger> folder name."""
    cleaned = re.sub(r"[^a-zA-Z0-9 _-]+", "", trigger.strip())
    cleaned = re.sub(r"s+", " ", cleaned).strip()
    return cleaned or "ohwx"


class SessionSecrets:
    """Process-memory-only holder for sensitive session tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._civitai_api_key: Optional[str] = None
        self._hf_token: Optional[str] = None

    def set_civitai_key(self, key: str) -> None:
        with self._lock:
            self._civitai_api_key = key.strip() or None

    def get_civitai_key(self) -> Optional[str]:
        with self._lock:
            return self._civitai_api_key

    def has_civitai_key(self) -> bool:
        with self._lock:
            return bool(self._civitai_api_key)

    def clear_civitai_key(self) -> None:
        with self._lock:
            self._civitai_api_key = None

    # --- Hugging Face session token (RAM-only, falls back to HF_TOKEN env) ---

    def set_hf_token(self, token: str) -> None:
        with self._lock:
            self._hf_token = token.strip() or None

    def get_hf_token(self) -> Optional[str]:
        with self._lock:
            if self._hf_token:
                return self._hf_token
        env_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()
        return env_tok or None

    def get_hf_token_source(self) -> str:
        with self._lock:
            if self._hf_token:
                return "session"
        env_tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or "").strip()
        return "env" if env_tok else "none"

    def has_hf_token(self) -> bool:
        return bool(self.get_hf_token())

    def clear_hf_token(self) -> None:
        with self._lock:
            self._hf_token = None


class ProjectStore:
    """Manages project state and directory layout under <workspace>/lora/<slug>/."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def project_dir(self, slug: str) -> Path:
        return get_paths()["projects"] / slug

    def meta_path(self, slug: str) -> Path:
        return self.project_dir(slug) / "project.json"

    def ensure_project_dirs(self, slug: str) -> dict[str, Path]:
        base = self.project_dir(slug)
        dirs = {
            "base": base,
            "raw": base / "raw",
            "img": base / "img",
            "output": base / "output",
            "samples": base / "output" / "sample",
            "config": base / "config",
            "logs": base / "logs",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return dirs

    def list_projects(self) -> list[dict[str, Any]]:
        projects_root = get_paths()["projects"]
        results: list[dict[str, Any]] = []
        if not projects_root.exists():
            return results
        for entry in sorted(projects_root.iterdir()):
            meta_file = entry / "project.json"
            if entry.is_dir() and meta_file.exists():
                try:
                    data = json.loads(meta_file.read_text(encoding="utf-8"))
                    results.append(data)
                except Exception:
                    continue
        results.sort(key=lambda p: p.get("updated_at", ""), reverse=True)
        return results

    def load_project(self, slug: str) -> Optional[dict[str, Any]]:
        meta_file = self.meta_path(slug)
        if not meta_file.exists():
            return None
        return json.loads(meta_file.read_text(encoding="utf-8"))

    def save_project(self, slug: str, data: dict[str, Any]) -> dict[str, Any]:
        """Persist project metadata while stripping any accidental secret keys."""
        with self._lock:
            self.ensure_project_dirs(slug)
            clean = {
                k: v
                for k, v in data.items()
                if "api_key" not in k.lower() and "token" not in k.lower() and "secret" not in k.lower()
            }
            clean["slug"] = slug
            clean["updated_at"] = datetime.now(timezone.utc).isoformat()
            clean.setdefault("created_at", clean["updated_at"])
            self.meta_path(slug).write_text(
                json.dumps(clean, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            return clean

    def create_or_update_project(self, payload: dict[str, Any]) -> dict[str, Any]:
        slug = slugify_project_name(payload["name"])
        existing = self.load_project(slug) or {}
        paths = get_paths()
        default_ckpt = str(paths["checkpoints"] / DEFAULT_CHECKPOINT["filename"])

        merged = {
            **existing,
            "slug": slug,
            "name": payload["name"].strip(),
            "trigger_word": payload.get("trigger_word", "ohwx woman").strip(),
            "model_family": payload.get("model_family", "pony"),
            "training_goal": payload.get("training_goal", "person"),
            "focus_note": payload.get("focus_note", "").strip(),
            "base_model_path": payload.get("base_model_path") or existing.get("base_model_path") or default_ckpt,
            "vae_mode": payload.get("vae_mode", "baked"),
            "vae_path": payload.get("vae_path", ""),
            "target_width": int(payload.get("target_width", 832)),
            "target_height": int(payload.get("target_height", 1152)),
            "use_pony_score_tags": bool(payload.get("use_pony_score_tags", False)),
            "keep_full_resolution": bool(payload.get("keep_full_resolution", existing.get("keep_full_resolution", False))),
            "training_engine": str(payload.get("training_engine") or existing.get("training_engine") or "kohya"),
            "images": existing.get("images", []),
            "cropped_dir": existing.get("cropped_dir", ""),
            "sample_prompts": existing.get("sample_prompts", []),
            "training_overrides": existing.get("training_overrides", {}),
        }
        return self.save_project(slug, merged)

    def get_cropped_subset_dir(self, slug: str, repeats: int, trigger_word: str) -> Path:
        dirs = self.ensure_project_dirs(slug)
        folder_name = f"{repeats}_{sanitize_trigger_folder(trigger_word)}"
        subset_dir = dirs["img"] / folder_name
        subset_dir.mkdir(parents=True, exist_ok=True)
        return subset_dir


session_secrets = SessionSecrets()
project_store = ProjectStore()
