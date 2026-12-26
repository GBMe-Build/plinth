"""Persistent searchable SQLite + disk gallery for both Plinth Native and Forge Neo generations."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import get_paths

_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.png$")


class GalleryStore:
    """Stores generated images and full JSON recipes in /workspace/plinth/gallery/."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def _gallery_dir(self) -> Path:
        d = get_paths()["gallery"]
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _db_path(self) -> Path:
        return self._gallery_dir() / "gallery.db"

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path()), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gallery_items (
                id TEXT PRIMARY KEY,
                filename TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                engine TEXT NOT NULL,
                checkpoint TEXT NOT NULL DEFAULT '',
                vae TEXT NOT NULL DEFAULT '',
                modules_json TEXT NOT NULL DEFAULT '[]',
                prompt TEXT NOT NULL DEFAULT '',
                negative_prompt TEXT NOT NULL DEFAULT '',
                loras_json TEXT NOT NULL DEFAULT '[]',
                lora_names TEXT NOT NULL DEFAULT '',
                sampler TEXT NOT NULL DEFAULT '',
                scheduler TEXT NOT NULL DEFAULT '',
                steps INTEGER NOT NULL DEFAULT 0,
                cfg_scale REAL NOT NULL DEFAULT 0,
                seed INTEGER NOT NULL DEFAULT 0,
                width INTEGER NOT NULL DEFAULT 0,
                height INTEGER NOT NULL DEFAULT 0,
                clip_skip INTEGER NOT NULL DEFAULT 2,
                enable_hr INTEGER NOT NULL DEFAULT 0,
                hr_scale REAL NOT NULL DEFAULT 1.5,
                hr_upscaler TEXT NOT NULL DEFAULT '',
                hr_steps INTEGER NOT NULL DEFAULT 0,
                hr_denoising REAL NOT NULL DEFAULT 0.35,
                hr_cfg REAL NOT NULL DEFAULT 0,
                enable_face_detailer INTEGER NOT NULL DEFAULT 0,
                recipe_json TEXT NOT NULL DEFAULT '{}',
                label TEXT NOT NULL DEFAULT '',
                parameters_text TEXT NOT NULL DEFAULT ''
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_gallery_created ON gallery_items(created_at DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_gallery_engine ON gallery_items(engine)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_gallery_seed ON gallery_items(seed)")
        return conn

    def make_filename(self, seed: Any, hires: bool = False, prefix: str = "plinth") -> str:
        try:
            seed_part = str(int(seed))
        except (TypeError, ValueError):
            seed_part = "0"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        suffix = "_hr" if hires else ""
        return f"{prefix}_{stamp}_{seed_part}{suffix}_{uuid.uuid4().hex[:6]}.png"

    def save_item(
        self,
        *,
        image_bytes: bytes,
        recipe: dict[str, Any],
        engine: str = "native",
        filename: Optional[str] = None,
        label: str = "",
        parameters_text: str = "",
    ) -> dict[str, Any]:
        gdir = self._gallery_dir()
        seed = recipe.get("seed", 0)
        try:
            seed_int = int(seed)
        except (TypeError, ValueError):
            seed_int = 0
        enable_hr = bool(recipe.get("enable_hr", False))

        fname = filename or self.make_filename(seed_int, hires=enable_hr)
        if not _SAFE_FILENAME_RE.match(fname):
            fname = self.make_filename(seed_int, hires=enable_hr)

        dest = gdir / fname
        if dest.exists():
            fname = self.make_filename(seed_int, hires=enable_hr)
            dest = gdir / fname

        tmp = dest.with_suffix(".png.part")
        tmp.write_bytes(image_bytes)
        tmp.replace(dest)

        item_id = f"gal_{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(timezone.utc).isoformat()
        loras = recipe.get("loras") or []
        lora_names = " ".join(
            str(l.get("name") or "") for l in loras if isinstance(l, dict)
        ).strip()
        modules = recipe.get("modules") or []

        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO gallery_items (
                        id, filename, created_at, engine, checkpoint, vae, modules_json,
                        prompt, negative_prompt, loras_json, lora_names,
                        sampler, scheduler, steps, cfg_scale, seed, width, height, clip_skip,
                        enable_hr, hr_scale, hr_upscaler, hr_steps, hr_denoising, hr_cfg,
                        enable_face_detailer, recipe_json, label, parameters_text
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item_id,
                        fname,
                        created_at,
                        str(engine or "native"),
                        str(recipe.get("checkpoint") or ""),
                        str(recipe.get("vae") or ""),
                        json.dumps(modules),
                        str(recipe.get("prompt") or ""),
                        str(recipe.get("negative_prompt") or ""),
                        json.dumps(loras),
                        lora_names,
                        str(recipe.get("sampler_name") or recipe.get("sampler") or ""),
                        str(recipe.get("scheduler") or ""),
                        int(recipe.get("steps") or 0),
                        float(recipe.get("cfg_scale") or 0.0),
                        seed_int,
                        int(recipe.get("width") or 0),
                        int(recipe.get("height") or 0),
                        int(recipe.get("clip_skip") or 2),
                        1 if enable_hr else 0,
                        float(recipe.get("hr_scale") or 1.5),
                        str(recipe.get("hr_upscaler") or ""),
                        int(recipe.get("hr_second_pass_steps") or 0),
                        float(recipe.get("denoising_strength") or 0.35),
                        float(recipe.get("hr_cfg") or 0.0),
                        1 if recipe.get("enable_face_detailer") else 0,
                        json.dumps(recipe),
                        str(label or ""),
                        str(parameters_text or ""),
                    ),
                )
                conn.commit()
            finally:
                conn.close()

        return self.get_item(item_id) or {
            "id": item_id,
            "filename": fname,
            "url": f"/api/gallery/file/{fname}",
            "thumb_url": f"/api/gallery/thumb/{fname}",
        }

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["loras"] = json.loads(d.pop("loras_json", "[]") or "[]")
        except ValueError:
            d["loras"] = []
        try:
            d["modules"] = json.loads(d.pop("modules_json", "[]") or "[]")
        except ValueError:
            d["modules"] = []
        try:
            d["recipe"] = json.loads(d.pop("recipe_json", "{}") or "{}")
        except ValueError:
            d["recipe"] = {}
        d["enable_hr"] = bool(d.get("enable_hr"))
        d["enable_face_detailer"] = bool(d.get("enable_face_detailer"))
        d["url"] = f"/api/gallery/file/{d['filename']}"
        d["thumb_url"] = f"/api/gallery/thumb/{d['filename']}"
        return d

    def list_items(
        self,
        *,
        q: str = "",
        lora: str = "",
        checkpoint: str = "",
        engine: str = "",
        seed: Optional[int] = None,
        limit: int = 48,
        offset: int = 0,
    ) -> dict[str, Any]:
        limit = max(1, min(200, int(limit)))
        offset = max(0, int(offset))
        where: list[str] = []
        params: list[Any] = []

        if q and q.strip():
            like = f"%{q.strip()}%"
            where.append("(prompt LIKE ? OR negative_prompt LIKE ? OR lora_names LIKE ? OR checkpoint LIKE ? OR label LIKE ?)")
            params.extend([like, like, like, like, like])
        if lora and lora.strip():
            where.append("(lora_names LIKE ? OR prompt LIKE ?)")
            like_l = f"%{lora.strip()}%"
            params.extend([like_l, like_l])
        if checkpoint and checkpoint.strip():
            where.append("checkpoint LIKE ?")
            params.append(f"%{checkpoint.strip()}%")
        if engine and engine.strip() and engine.strip().lower() != "all":
            where.append("engine = ?")
            params.append(engine.strip().lower())
        if seed is not None:
            where.append("seed = ?")
            params.append(int(seed))

        clause = (" WHERE " + " AND ".join(where)) if where else ""

        with self._lock:
            conn = self._connect()
            try:
                total = conn.execute(f"SELECT COUNT(*) FROM gallery_items{clause}", params).fetchone()[0]
                rows = conn.execute(
                    f"SELECT * FROM gallery_items{clause} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    [*params, limit, offset],
                ).fetchall()
            finally:
                conn.close()

        return {
            "items": [self._row_to_dict(r) for r in rows],
            "total": int(total),
            "limit": limit,
            "offset": offset,
        }

    def get_item(self, item_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT * FROM gallery_items WHERE id = ?", (item_id,)).fetchone()
            finally:
                conn.close()
        return self._row_to_dict(row) if row else None

    def delete_item(self, item_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT filename FROM gallery_items WHERE id = ?", (item_id,)).fetchone()
                if not row:
                    return False
                fname = row["filename"]
                conn.execute("DELETE FROM gallery_items WHERE id = ?", (item_id,))
                conn.commit()
            finally:
                conn.close()
        try:
            fpath = self.get_file_path(fname)
            if fpath and fpath.exists():
                fpath.unlink()
        except Exception:
            pass
        try:
            tpath = self._thumb_file_path(fname)
            if tpath and tpath.exists():
                tpath.unlink()
        except Exception:
            pass
        return True

    def _thumbs_dir(self) -> Path:
        d = self._gallery_dir() / "thumbs"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _thumb_file_path(self, filename: str) -> Optional[Path]:
        if not filename or not _SAFE_FILENAME_RE.match(filename):
            return None
        tdir = self._thumbs_dir().resolve()
        target = (tdir / f"{Path(filename).stem}.webp").resolve()
        if target.parent != tdir:
            return None
        return target

    def get_thumb_path(self, filename: str, max_size: int = 384) -> Optional[Path]:
        src = self.get_file_path(filename)
        if not src or not src.is_file():
            return None
        tpath = self._thumb_file_path(filename)
        if tpath is None:
            return None
        try:
            src_mtime = src.stat().st_mtime_ns
            if tpath.is_file() and tpath.stat().st_size > 0 and tpath.stat().st_mtime_ns >= src_mtime:
                return tpath
        except OSError:
            pass
        try:
            from PIL import Image

            with Image.open(src) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                tmp = tpath.with_suffix(".webp.part")
                rgb.save(tmp, format="WEBP", quality=82, method=4)
                tmp.replace(tpath)
            return tpath
        except Exception:
            return None

    def get_file_path(self, filename: str) -> Optional[Path]:
        if not filename or not _SAFE_FILENAME_RE.match(filename):
            return None
        gdir = self._gallery_dir().resolve()
        target = (gdir / filename).resolve()
        if target.parent != gdir:
            return None
        return target


gallery_store = GalleryStore()
