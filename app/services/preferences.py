"""Portable preference rating storage, zip export/import-merge, and hybrid LoRA training prep."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import threading
import uuid
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.config import ALLOWED_IMAGE_EXTENSIONS, DEFAULT_CHECKPOINT, get_paths
from app.services.preference_steering import (
    compute_prompt_hash,
    evaluate_steering_readiness,
    infer_model_family,
    strip_lora_tags,
)
from app.state import project_store, slugify_project_name


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso_ts(ts: str) -> float:
    if not ts:
        return 0.0
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return 0.0


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_filename_stem(name: str, fallback: str = "pref_lora") -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name or "").strip()).strip("_")
    return s or fallback


def next_versioned_pref_name(base_name: str, existing_names: set[str]) -> str:
    """Return <base>_pref_v1 (or _pref_v2, _pref_v3, ...) never colliding with existing_names."""
    stem = _safe_filename_stem(base_name, "lora")
    # Strip trailing .safetensors or existing _pref_vN suffix
    stem = re.sub(r"\.safetensors$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_pref_v\d+$", "", stem, flags=re.IGNORECASE)
    lower_existing = {n.lower() for n in existing_names}
    version = 1
    while True:
        cand = f"{stem}_pref_v{version}"
        if cand.lower() not in lower_existing and f"{cand}.safetensors".lower() not in lower_existing:
            return cand
        version += 1


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except Exception:
        return False


class PreferenceStore:
    """Thread-safe JSONL store for user thumbs-up / thumbs-down ratings under <workspace>/preferences/."""

    def __init__(self, preferences_dir: Optional[Path] = None) -> None:
        self._fixed_dir = Path(preferences_dir) if preferences_dir is not None else None
        self._lock = threading.RLock()

    @property
    def prefs_dir(self) -> Path:
        d = self._fixed_dir if self._fixed_dir is not None else get_paths()["preferences"]
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def ratings_path(self) -> Path:
        return self.prefs_dir / "ratings.jsonl"

    @property
    def imported_images_dir(self) -> Path:
        d = self.prefs_dir / "imported_images"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def resolve_image_path(
        self,
        image_ref: str,
        image_path: Optional[str] = None,
    ) -> Optional[Path]:
        """Resolve an image_ref URL or local path safely to an existing file on disk."""
        paths = get_paths()
        allowed_roots = [paths["root"], self.prefs_dir]

        # 1. Explicit local path if provided and within allowed roots
        if image_path:
            p = Path(str(image_path))
            if p.is_file() and any(_is_within(p, r) for r in allowed_roots):
                return p.resolve()

        ref = str(image_ref or "").strip()
        if not ref:
            return None

        # Strip query string if any
        ref_clean = ref.split("?", 1)[0]

        # 2. Gallery URL: /api/gallery/<id>/image
        m_gal = re.match(r"^/api/gallery/([^/]+)/image$", ref_clean)
        if m_gal:
            gid = m_gal.group(1)
            gal_dir = paths["gallery"]
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                cand = gal_dir / f"{gid}{ext}"
                if cand.is_file():
                    return cand.resolve()
            # Fallback: check gallery index JSON if id differs from filename
            idx_file = gal_dir / "index.json"
            if idx_file.is_file():
                try:
                    items = json.loads(idx_file.read_text(encoding="utf-8"))
                    for it in (items if isinstance(items, list) else []):
                        if str(it.get("id")) == gid and it.get("filename"):
                            cand = gal_dir / str(it["filename"])
                            if cand.is_file():
                                return cand.resolve()
                except Exception:
                    pass

        # 3. Project sample URL: /api/projects/<slug>/samples/<filename>
        m_samp = re.match(r"^/api/projects/([^/]+)/samples/([^/]+)$", ref_clean)
        if m_samp:
            slug, fname = m_samp.group(1), m_samp.group(2)
            cand = paths["projects"] / slug / "output" / "sample" / fname
            if cand.is_file() and _is_within(cand, paths["projects"]):
                return cand.resolve()

        # 4. Imported preferences image URL: /api/preferences/images/<filename>
        m_imp = re.match(r"^/api/preferences/images/([^/]+)$", ref_clean)
        if m_imp:
            fname = m_imp.group(1)
            cand = self.imported_images_dir / fname
            if cand.is_file() and _is_within(cand, self.imported_images_dir):
                return cand.resolve()

        # 5. Direct local path within workspace or prefs_dir
        p = Path(ref_clean)
        if p.is_file() and any(_is_within(p, r) for r in allowed_roots):
            return p.resolve()

        return None

    def load_ratings(self) -> list[dict[str, Any]]:
        with self._lock:
            p = self.ratings_path
            if not p.is_file():
                return []
            by_ref: dict[str, dict[str, Any]] = {}
            order: list[str] = []
            for raw_line in p.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                ref = str(rec.get("image_ref") or "").strip()
                if not ref:
                    continue
                if ref not in by_ref:
                    order.append(ref)
                by_ref[ref] = rec
            return [by_ref[k] for k in order]

    def _save_ratings(self, records: list[dict[str, Any]]) -> None:
        with self._lock:
            p = self.ratings_path
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".jsonl.tmp.{uuid.uuid4().hex[:8]}")
            lines = [json.dumps(r, ensure_ascii=False) for r in records]
            tmp.write_text(("\n".join(lines) + ("\n" if lines else "")), encoding="utf-8")
            os.replace(tmp, p)

    def build_dpo_pairs(self) -> list[dict[str, Any]]:
        """Build resolved (winner, loser) DPO pairs from rated images sharing a prompt_hash."""
        records = self.load_ratings()
        if not records:
            return []
        dedup_by_key: dict[str, dict[str, Any]] = {}
        for r in records:
            key = str(r.get("image_sha256") or "") or str(r.get("image_ref") or "")
            if not key:
                continue
            prev = dedup_by_key.get(key)
            if prev is None or _parse_iso_ts(str(r.get("timestamp") or "")) >= _parse_iso_ts(str(prev.get("timestamp") or "")):
                dedup_by_key[key] = r

        ups_by_ph: dict[str, list[dict[str, Any]]] = defaultdict(list)
        downs_by_ph: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in dedup_by_key.values():
            ph = str(r.get("prompt_hash") or "") or compute_prompt_hash(str((r.get("params") or {}).get("prompt") or ""))
            if r.get("verdict") == "up":
                ups_by_ph[ph].append(r)
            elif r.get("verdict") == "down":
                downs_by_ph[ph].append(r)

        pairs: list[dict[str, Any]] = []
        for ph in sorted(set(ups_by_ph.keys()) & set(downs_by_ph.keys())):
            u_list = sorted(ups_by_ph[ph], key=lambda x: _parse_iso_ts(str(x.get("timestamp") or "")), reverse=True)
            d_list = sorted(downs_by_ph[ph], key=lambda x: _parse_iso_ts(str(x.get("timestamp") or "")), reverse=True)
            for i in range(min(len(u_list), len(d_list))):
                u_rec, d_rec = u_list[i], d_list[i]
                w_src = self.resolve_image_path(str(u_rec.get("image_ref") or ""), u_rec.get("image_path"))
                l_src = self.resolve_image_path(str(d_rec.get("image_ref") or ""), d_rec.get("image_path"))
                if w_src is None or not w_src.is_file() or l_src is None or not l_src.is_file():
                    continue
                raw_prompt = str((u_rec.get("params") or {}).get("prompt") or (d_rec.get("params") or {}).get("prompt") or "")
                pairs.append(
                    {
                        "prompt_hash": ph,
                        "winner_path": str(w_src),
                        "loser_path": str(l_src),
                        "caption": strip_lora_tags(raw_prompt),
                        "winner_sha256": str(u_rec.get("image_sha256") or ""),
                        "loser_sha256": str(d_rec.get("image_sha256") or ""),
                    }
                )
        return pairs

    def _count_pairs(self, records: list[dict[str, Any]]) -> int:
        ups_by_ph: Counter[str] = Counter()
        downs_by_ph: Counter[str] = Counter()
        for r in records:
            ph = str(r.get("prompt_hash") or "")
            if not ph:
                continue
            if r.get("verdict") == "up":
                ups_by_ph[ph] += 1
            elif r.get("verdict") == "down":
                downs_by_ph[ph] += 1
        return sum(min(ups_by_ph[ph], downs_by_ph[ph]) for ph in ups_by_ph)

    def get_summary(
        self,
        *,
        checkpoint: str = "",
        model_family: str = "",
        loras: Optional[list[Any]] = None,
    ) -> dict[str, Any]:
        records = self.load_ratings()
        by_ref = {str(r["image_ref"]): r for r in records if r.get("image_ref")}
        up = sum(1 for r in records if r.get("verdict") == "up")
        down = sum(1 for r in records if r.get("verdict") == "down")
        distinct_prompts = len({str(r.get("prompt_hash") or "") for r in records if r.get("prompt_hash")})
        paired_count = self._count_pairs(records)

        fam = str(model_family or "").strip().lower()
        if fam in ("", "auto", "automatic"):
            fam = infer_model_family(checkpoint) if checkpoint else ""

        readiness = evaluate_steering_readiness(
            records,
            model_family=fam,
            active_checkpoint=checkpoint,
            active_loras=loras,
        )
        return {
            "by_ref": by_ref,
            "ratings": records,
            "up": up,
            "down": down,
            "total": len(records),
            "distinct_prompts": distinct_prompts,
            "paired_count": paired_count,
            "steering_ready": bool(readiness["ready"]),
            "steering_status_text": str(readiness["status_text"]),
            "steering_scope": readiness.get("scope", "all"),
            "steering_family": readiness.get("model_family", fam or "all"),
        }

    def rate_image(self, payload: dict[str, Any]) -> dict[str, Any]:
        image_ref = str(payload.get("image_ref") or "").strip()
        if not image_ref:
            raise ValueError("image_ref is required.")

        raw_verdict = payload.get("verdict")
        verdict = str(raw_verdict).strip().lower() if raw_verdict is not None else ""
        if verdict not in ("", "up", "down", "clear", "none"):
            raise ValueError(f"Invalid verdict: {raw_verdict!r}. Must be 'up', 'down', or empty to clear.")

        with self._lock:
            records = self.load_ratings()
            existing_idx: Optional[int] = None
            for i, r in enumerate(records):
                if str(r.get("image_ref") or "") == image_ref:
                    existing_idx = i
                    break

            # Mutually exclusive toggle: re-clicking same verdict clears it
            if verdict in ("", "clear", "none") or (
                existing_idx is not None and str(records[existing_idx].get("verdict")) == verdict
            ):
                if existing_idx is not None:
                    records.pop(existing_idx)
                    self._save_ratings(records)
                summary = self.get_summary()
                return {
                    "action": "cleared",
                    "image_ref": image_ref,
                    "verdict": None,
                    "record": None,
                    **{k: summary[k] for k in ("up", "down", "total", "distinct_prompts", "paired_count", "steering_ready", "steering_status_text")},
                }

            params = dict(payload.get("params") or {})
            prompt = str(params.get("prompt") or payload.get("prompt") or "")
            if prompt and "prompt" not in params:
                params["prompt"] = prompt
            checkpoint = str(params.get("checkpoint") or payload.get("checkpoint") or "")
            if checkpoint and "checkpoint" not in params:
                params["checkpoint"] = checkpoint

            resolved = self.resolve_image_path(image_ref, payload.get("image_path"))
            image_sha256 = str(payload.get("image_sha256") or "").strip()

            # Optional base64 fallback so images without a persistent file can still be exported/trained
            image_b64 = payload.get("image_b64")
            if resolved is None and image_b64:
                raw_b64 = str(image_b64).split(",", 1)[-1]
                try:
                    raw_bytes = base64.b64decode(raw_b64)
                    image_sha256 = hashlib.sha256(raw_bytes).hexdigest()
                    saved_path = self.imported_images_dir / f"{image_sha256[:24]}.png"
                    if not saved_path.exists():
                        saved_path.write_bytes(raw_bytes)
                    resolved = saved_path
                except Exception:
                    pass

            if resolved is not None and not image_sha256:
                try:
                    image_sha256 = compute_file_sha256(resolved)
                except Exception:
                    image_sha256 = ""

            source = str(payload.get("source") or "generate").strip().lower()
            if source not in ("generate", "gallery", "train_preview"):
                source = "generate"

            model_family = str(payload.get("model_family") or "").strip().lower()
            if model_family not in ("pony", "sdxl", "illustrious"):
                model_family = infer_model_family(checkpoint)

            prompt_hash = compute_prompt_hash(prompt)
            timestamp = str(payload.get("timestamp") or _utc_now_iso())

            record: dict[str, Any] = {
                "id": (
                    str(records[existing_idx].get("id"))
                    if existing_idx is not None and records[existing_idx].get("id")
                    else uuid.uuid4().hex[:12]
                ),
                "image_ref": image_ref,
                "image_path": str(resolved) if resolved is not None else str(payload.get("image_path") or ""),
                "image_sha256": image_sha256,
                "verdict": verdict,
                "source": source,
                "model_family": model_family,
                "params": params,
                "prompt_hash": prompt_hash,
                "timestamp": timestamp,
            }

            action = "updated" if existing_idx is not None else "created"
            if existing_idx is not None:
                records[existing_idx] = record
            else:
                records.append(record)
            self._save_ratings(records)

            summary = self.get_summary(checkpoint=checkpoint, model_family=model_family)
            return {
                "action": action,
                "image_ref": image_ref,
                "verdict": verdict,
                "record": record,
                **{k: summary[k] for k in ("up", "down", "total", "distinct_prompts", "paired_count", "steering_ready", "steering_status_text")},
            }

    def clear_ratings(self) -> dict[str, Any]:
        with self._lock:
            self._save_ratings([])
            return {
                "cleared": True,
                "up": 0,
                "down": 0,
                "total": 0,
                "distinct_prompts": 0,
                "paired_count": 0,
                "steering_ready": False,
                "steering_status_text": evaluate_steering_readiness([])["status_text"],
            }

    def export_zip_bytes(self) -> bytes:
        with self._lock:
            records = self.load_ratings()
            buf = io.BytesIO()
            exported_lines: list[str] = []
            added_images: set[str] = set()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for rec in records:
                    rec_copy = dict(rec)
                    img_path = self.resolve_image_path(
                        str(rec.get("image_ref") or ""),
                        rec.get("image_path"),
                    )
                    if img_path is not None and img_path.is_file():
                        ext = img_path.suffix.lower() if img_path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS else ".png"
                        sha = str(rec.get("image_sha256") or "") or compute_file_sha256(img_path)
                        rec_copy["image_sha256"] = sha
                        arc_name = f"images/{sha[:24]}{ext}"
                        rec_copy["export_image_rel"] = arc_name
                        if arc_name not in added_images:
                            zf.write(img_path, arcname=arc_name)
                            added_images.add(arc_name)
                    exported_lines.append(json.dumps(rec_copy, ensure_ascii=False))
                zf.writestr("ratings.jsonl", ("\n".join(exported_lines) + ("\n" if exported_lines else "")).encode("utf-8"))
            return buf.getvalue()

    def import_zip_bytes(self, zip_bytes: bytes) -> dict[str, Any]:
        with self._lock:
            try:
                zf = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
            except zipfile.BadZipFile as exc:
                raise ValueError("Uploaded file is not a valid .zip archive.") from exc

            extracted_map: dict[str, Path] = {}
            imported_records: list[dict[str, Any]] = []

            with zf:
                for info in zf.infolist():
                    name = info.filename.replace("\\", "/")
                    # Zip-slip & symlink protection
                    if name.startswith("/") or name.startswith("~") or ".." in Path(name).parts:
                        raise ValueError(f"Unsafe zip entry path blocked: {info.filename!r}")
                    # Reject unix symlinks in zip external_attr
                    unix_mode = (info.external_attr >> 16) & 0o170000
                    if unix_mode == 0o120000:
                        raise ValueError(f"Symlink entry blocked in zip: {info.filename!r}")
                    if info.is_dir():
                        continue

                    if name == "ratings.jsonl":
                        text = zf.read(info).decode("utf-8", errors="replace")
                        for raw_line in text.splitlines():
                            line = raw_line.strip()
                            if not line:
                                continue
                            try:
                                obj = json.loads(line)
                                if isinstance(obj, dict):
                                    imported_records.append(obj)
                            except Exception:
                                continue
                    elif name.startswith("images/"):
                        base = Path(name).name
                        ext = Path(base).suffix.lower()
                        if not base or ext not in ALLOWED_IMAGE_EXTENSIONS:
                            continue
                        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", base)
                        dest = (self.imported_images_dir / safe_name).resolve()
                        if not _is_within(dest, self.imported_images_dir):
                            raise ValueError(f"Unsafe image path blocked: {info.filename!r}")
                        data = zf.read(info)
                        if not dest.exists():
                            dest.write_bytes(data)
                        extracted_map[name] = dest

            existing = self.load_ratings()
            by_sha: dict[str, int] = {}
            by_ref: dict[str, int] = {}
            for idx, r in enumerate(existing):
                sha = str(r.get("image_sha256") or "").strip()
                ref = str(r.get("image_ref") or "").strip()
                if sha:
                    by_sha[sha] = idx
                if ref:
                    by_ref[ref] = idx

            added = 0
            updated = 0
            skipped = 0
            conflicts_kept_newest = 0

            for raw_rec in imported_records:
                verdict = str(raw_rec.get("verdict") or "").strip().lower()
                if verdict not in ("up", "down"):
                    skipped += 1
                    continue

                rec = dict(raw_rec)
                rel = str(rec.pop("export_image_rel", "") or "").replace("\\", "/")
                if rel and rel in extracted_map:
                    rec["image_path"] = str(extracted_map[rel])
                    if not rec.get("image_ref"):
                        rec["image_ref"] = f"/api/preferences/images/{extracted_map[rel].name}"
                    if not rec.get("image_sha256"):
                        rec["image_sha256"] = compute_file_sha256(extracted_map[rel])

                ref = str(rec.get("image_ref") or "").strip()
                sha = str(rec.get("image_sha256") or "").strip()
                if not ref:
                    if sha:
                        ref = f"imported:{sha[:16]}"
                        rec["image_ref"] = ref
                    else:
                        skipped += 1
                        continue

                params = dict(rec.get("params") or {})
                if not rec.get("prompt_hash"):
                    rec["prompt_hash"] = compute_prompt_hash(str(params.get("prompt") or ""))
                if not rec.get("model_family"):
                    rec["model_family"] = infer_model_family(
                        str(params.get("checkpoint") or ""),
                        str(params.get("prompt") or ""),
                    )
                if not rec.get("id"):
                    rec["id"] = uuid.uuid4().hex[:12]
                if not rec.get("timestamp"):
                    rec["timestamp"] = _utc_now_iso()

                match_idx: Optional[int] = None
                if sha and sha in by_sha:
                    match_idx = by_sha[sha]
                elif ref in by_ref:
                    match_idx = by_ref[ref]

                if match_idx is None:
                    new_idx = len(existing)
                    existing.append(rec)
                    if sha:
                        by_sha[sha] = new_idx
                    by_ref[ref] = new_idx
                    added += 1
                else:
                    cur = existing[match_idx]
                    cur_ts = _parse_iso_ts(str(cur.get("timestamp") or ""))
                    imp_ts = _parse_iso_ts(str(rec.get("timestamp") or ""))
                    if cur.get("verdict") != rec.get("verdict"):
                        conflicts_kept_newest += 1
                    if imp_ts > cur_ts:
                        # Preserve local image_path if imported record had none
                        if not rec.get("image_path") and cur.get("image_path"):
                            rec["image_path"] = cur["image_path"]
                        existing[match_idx] = rec
                        if sha:
                            by_sha[sha] = match_idx
                        by_ref[ref] = match_idx
                        updated += 1
                    else:
                        skipped += 1

            self._save_ratings(existing)
            total_up = sum(1 for r in existing if r.get("verdict") == "up")
            total_down = sum(1 for r in existing if r.get("verdict") == "down")
            return {
                "added": added,
                "updated": updated,
                "skipped": skipped,
                "conflicts_kept_newest": conflicts_kept_newest,
                "total_up": total_up,
                "total_down": total_down,
            }

    def list_lora_targets(self) -> list[dict[str, Any]]:
        """List all saved .safetensors LoRAs (Plinth training projects + models/loras folder)."""
        paths = get_paths()
        targets: list[dict[str, Any]] = []
        seen_paths: set[str] = set()

        # 1. Plinth training projects with exported .safetensors
        for proj in project_store.list_projects():
            slug = str(proj.get("slug") or "")
            if not slug:
                continue
            dirs = project_store.ensure_project_dirs(slug)
            out_dir = dirs["output"]
            # Locate replay cropped dir if present (<project>/img/<subset_dir> or <project>/img)
            cropped_dir = ""
            img_dir = dirs["img"]
            if img_dir.is_dir():
                sub_dirs = [d for d in sorted(img_dir.iterdir()) if d.is_dir()]
                if sub_dirs:
                    cropped_dir = str(sub_dirs[0])
                elif any(f.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS for f in img_dir.iterdir() if f.is_file()):
                    cropped_dir = str(img_dir)

            if out_dir.is_dir():
                sf_files = sorted(out_dir.glob("*.safetensors"), key=lambda p: p.stat().st_mtime, reverse=True)
                for sf in sf_files:
                    rp = str(sf.resolve())
                    if rp in seen_paths:
                        continue
                    seen_paths.add(rp)
                    targets.append(
                        {
                            "label": f"{proj.get('name') or slug} — {sf.name}",
                            "name": sf.stem,
                            "filename": sf.name,
                            "file_path": rp,
                            "source": "project",
                            "project_slug": slug,
                            "cropped_dir": cropped_dir,
                            "base_model_path": str(proj.get("base_model_path") or ""),
                            "model_family": str(proj.get("model_family") or "sdxl"),
                        }
                    )

        # 2. All saved .safetensors in models/loras
        loras_dir = paths["loras"]
        if loras_dir.is_dir():
            for sf in sorted(loras_dir.rglob("*.safetensors")):
                rp = str(sf.resolve())
                if rp in seen_paths:
                    continue
                seen_paths.add(rp)
                rel = str(sf.relative_to(loras_dir)).replace("\\", "/")
                targets.append(
                    {
                        "label": rel,
                        "name": sf.stem,
                        "filename": sf.name,
                        "file_path": rp,
                        "source": "loras_folder",
                        "project_slug": "",
                        "cropped_dir": "",
                        "base_model_path": "",
                        "model_family": infer_model_family(sf.name, ""),
                    }
                )

        return targets

    def prepare_training_project(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Build a preference training project + preference_manifest.json for Mode (a) or Mode (b)."""
        mode = str(payload.get("mode") or "new").strip().lower()
        if mode not in ("new", "continue"):
            raise ValueError("mode must be 'new' or 'continue'.")

        paths = get_paths()
        records = self.load_ratings()
        if not records:
            raise ValueError("No ratings found. Rate some images with 👍 / 👎 first.")

        starting_lora_path = ""
        replay_cropped_dir = ""
        base_checkpoint = str(payload.get("base_checkpoint") or "").strip()
        model_family = str(payload.get("model_family") or "").strip().lower()
        if model_family in ("auto", "automatic"):
            model_family = ""

        existing_names: set[str] = {p.get("slug", "") for p in project_store.list_projects()}
        if paths["loras"].is_dir():
            for sf in paths["loras"].rglob("*.safetensors"):
                existing_names.add(sf.stem)
                existing_names.add(sf.name)

        if mode == "continue":
            starting_lora_path = str(payload.get("target_lora_path") or "").strip()
            if not starting_lora_path or not Path(starting_lora_path).is_file():
                raise ValueError("A valid existing .safetensors LoRA must be selected for Continue mode.")
            lora_file = Path(starting_lora_path)
            target_slug = str(payload.get("target_project_slug") or "").strip()
            if target_slug:
                src_proj = project_store.load_project(target_slug)
                if src_proj:
                    if not base_checkpoint:
                        base_checkpoint = str(src_proj.get("base_model_path") or "")
                    if not model_family:
                        model_family = str(src_proj.get("model_family") or "")
            replay_cropped_dir = str(payload.get("replay_cropped_dir") or "").strip()
            if not replay_cropped_dir and target_slug:
                img_dir = project_store.project_dir(target_slug) / "img"
                if img_dir.is_dir():
                    subs = [d for d in sorted(img_dir.iterdir()) if d.is_dir()]
                    if subs:
                        replay_cropped_dir = str(subs[0])
            raw_name = str(payload.get("name") or "").strip() or next_versioned_pref_name(lora_file.stem, existing_names)
            output_name = next_versioned_pref_name(raw_name, existing_names) if raw_name.lower() == lora_file.stem.lower() else _safe_filename_stem(raw_name)
        else:
            raw_name = str(payload.get("name") or "taste_lora").strip() or "taste_lora"
            output_name = _safe_filename_stem(raw_name, "taste_lora")

        # Resolve base_checkpoint path if given as filename
        base_model_path = ""
        if base_checkpoint:
            cand = Path(base_checkpoint)
            if cand.is_file():
                base_model_path = str(cand)
            else:
                ck_cand = paths["checkpoints"] / base_checkpoint
                if ck_cand.is_file():
                    base_model_path = str(ck_cand)
                else:
                    base_model_path = base_checkpoint

        if not model_family:
            model_family = infer_model_family(base_checkpoint or base_model_path, "")

        # Deduplicate ratings by image_sha256 (keeping newest timestamp)
        dedup_by_key: dict[str, dict[str, Any]] = {}
        for r in records:
            verdict = str(r.get("verdict") or "").strip().lower()
            if verdict not in ("up", "down"):
                continue
            rec_fam = str(r.get("model_family") or "").strip().lower()
            if model_family and rec_fam and rec_fam != model_family and bool(payload.get("filter_by_family", False)):
                continue
            sha = str(r.get("image_sha256") or "").strip()
            key = sha if sha else str(r.get("image_ref") or "")
            if not key:
                continue
            prev = dedup_by_key.get(key)
            if prev is None or _parse_iso_ts(str(r.get("timestamp") or "")) >= _parse_iso_ts(str(prev.get("timestamp") or "")):
                dedup_by_key[key] = r

        deduped = list(dedup_by_key.values())
        ups_by_ph: dict[str, list[dict[str, Any]]] = defaultdict(list)
        downs_by_ph: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for r in deduped:
            ph = str(r.get("prompt_hash") or "") or compute_prompt_hash(str((r.get("params") or {}).get("prompt") or ""))
            if r.get("verdict") == "up":
                ups_by_ph[ph].append(r)
            elif r.get("verdict") == "down":
                downs_by_ph[ph].append(r)

        pairs: list[dict[str, Any]] = []
        unpaired_up: list[dict[str, Any]] = []
        skipped_unpaired_down = 0

        all_phs = sorted(set(ups_by_ph.keys()) | set(downs_by_ph.keys()))
        for ph in all_phs:
            u_list = sorted(ups_by_ph.get(ph, []), key=lambda x: _parse_iso_ts(str(x.get("timestamp") or "")), reverse=True)
            d_list = sorted(downs_by_ph.get(ph, []), key=lambda x: _parse_iso_ts(str(x.get("timestamp") or "")), reverse=True)
            n_pair = min(len(u_list), len(d_list))
            for i in range(n_pair):
                pairs.append({"prompt_hash": ph, "up": u_list[i], "down": d_list[i]})
            for i in range(n_pair, len(u_list)):
                unpaired_up.append(u_list[i])
            if len(d_list) > n_pair:
                skipped_unpaired_down += len(d_list) - n_pair

        all_up = [p["up"] for p in pairs] + unpaired_up
        if not all_up:
            raise ValueError("At least 1 👍 liked image is required to prepare preference training.")

        # Pose-lock warning: >50% of up images share one prompt_hash or one seed family
        warnings: list[str] = []
        if skipped_unpaired_down > 0:
            warnings.append(
                f"Skipped {skipped_unpaired_down} unpaired 👎 image(s) (no matching 👍 on the same prompt)."
            )
        if len(all_up) >= 3:
            ph_counts = Counter(
                str(r.get("prompt_hash") or "") or compute_prompt_hash(str((r.get("params") or {}).get("prompt") or ""))
                for r in all_up
            )
            top_ph, top_ph_count = ph_counts.most_common(1)[0]
            if top_ph_count / float(len(all_up)) > 0.5:
                warnings.append(
                    f"Pose-lock risk: {top_ph_count}/{len(all_up)} liked images ({int(round(100 * top_ph_count / len(all_up)))}%) share the same prompt. Add more varied prompts for better generalization."
                )
            seeds = []
            for r in all_up:
                s = (r.get("params") or {}).get("seed")
                try:
                    if s is not None and int(s) >= 0:
                        seeds.append(int(s))
                except Exception:
                    pass
            if len(seeds) >= 3:
                # Group seeds within +/- 10 as a seed family
                seeds_sorted = sorted(seeds)
                best_cluster = 1
                for i, s0 in enumerate(seeds_sorted):
                    cluster = sum(1 for s1 in seeds_sorted if abs(s1 - s0) <= 10)
                    best_cluster = max(best_cluster, cluster)
                if best_cluster / float(len(all_up)) > 0.5:
                    warnings.append(
                        f"Seed-family warning: {best_cluster}/{len(all_up)} liked images come from the same seed family. Mixing more seeds helps avoid pose lock."
                    )

        # Create Plinth project directory & copy images + stripped captions
        slug = slugify_project_name(output_name)
        if project_store.load_project(slug) is not None:
            slug = f"{slug}_{uuid.uuid4().hex[:4]}"
        dirs = project_store.ensure_project_dirs(slug)
        subset_dir = dirs["img"] / f"10_{slug}"
        subset_dir.mkdir(parents=True, exist_ok=True)
        pref_down_dir = dirs["base"] / "pref_down"
        pref_down_dir.mkdir(parents=True, exist_ok=True)

        def _stage_image(rec: dict[str, Any], target_dir: Path, prefix: str, idx: int) -> tuple[str, str]:
            src = self.resolve_image_path(str(rec.get("image_ref") or ""), rec.get("image_path"))
            raw_prompt = str((rec.get("params") or {}).get("prompt") or "")
            caption = strip_lora_tags(raw_prompt)
            ext = src.suffix.lower() if (src is not None and src.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS) else ".png"
            fname = f"{prefix}_{idx:04d}{ext}"
            dst = target_dir / fname
            if src is not None and src.is_file():
                shutil.copy2(src, dst)
            else:
                # Keep reference path even if file was missing on disk (e.g. metadata-only test)
                dst = Path(str(rec.get("image_path") or dst))
            cap_path = target_dir / f"{prefix}_{idx:04d}.txt"
            cap_path.write_text(caption, encoding="utf-8")
            return str(dst), caption

        manifest_pairs: list[dict[str, Any]] = []
        for idx, p in enumerate(pairs):
            w_path, w_cap = _stage_image(p["up"], subset_dir, "pair_w", idx)
            l_path, l_cap = _stage_image(p["down"], pref_down_dir, "pair_l", idx)
            manifest_pairs.append(
                {
                    "prompt_hash": p["prompt_hash"],
                    "winner_path": w_path,
                    "loser_path": l_path,
                    "caption": w_cap or l_cap,
                    "winner_sha256": str(p["up"].get("image_sha256") or ""),
                    "loser_sha256": str(p["down"].get("image_sha256") or ""),
                }
            )

        manifest_unpaired_up: list[dict[str, Any]] = []
        for idx, u in enumerate(unpaired_up):
            u_path, u_cap = _stage_image(u, subset_dir, "sft_up", idx)
            manifest_unpaired_up.append(
                {
                    "prompt_hash": str(u.get("prompt_hash") or ""),
                    "image_path": u_path,
                    "caption": u_cap,
                    "image_sha256": str(u.get("image_sha256") or ""),
                }
            )

        has_dpo = len(manifest_pairs) > 0
        num_items = len(manifest_pairs) + len(manifest_unpaired_up)

        if mode == "continue":
            target_steps = max(150, min(400, num_items * 15))
            epochs = max(2, min(10, int(round(target_steps / max(1, num_items * 2)))))
            repeats = max(1, int(round(target_steps / max(1, num_items * epochs))))
            recommended_overrides: dict[str, Any] = {
                "unet_lr": 3e-5,
                "text_encoder_lr": 0.0,
                "lr_warmup_percent": 15.0,
                "lr_scheduler": "cosine",
                "ema_decay": 0.99,
                "min_snr_gamma": 5.0,
                "ip_noise_gamma": 0.05,
                "huber_schedule": "snr",
                "huber_c": 0.1,
                "enable_face_loss_mask": True,
                "face_loss_weight": 2.0,
                "epochs": epochs,
                "repeats": repeats,
                "target_steps": target_steps,
                "replay_ratio": 0.35 if replay_cropped_dir else 0.0,
                "starting_lora_path": starting_lora_path,
                "output_name": output_name,
            }
        else:
            dim = 16 if num_items < 15 else 32
            alpha = 8 if num_items < 15 else 16
            target_steps = max(600, min(1200, num_items * 40))
            epochs = max(4, min(12, int(round(target_steps / max(1, num_items * 5)))))
            repeats = max(1, int(round(target_steps / max(1, num_items * epochs))))
            recommended_overrides = {
                "network_dim": dim,
                "network_alpha": alpha,
                "unet_lr": 8e-5,
                "text_encoder_lr": 0.0 if has_dpo else 1e-5,
                "te_freeze_ratio": 0.0 if has_dpo else 0.5,
                "lr_warmup_percent": 10.0,
                "lr_scheduler": "cosine",
                "ema_decay": 0.995,
                "min_snr_gamma": 5.0,
                "ip_noise_gamma": 0.05,
                "huber_schedule": "snr",
                "huber_c": 0.1,
                "enable_face_loss_mask": True,
                "face_loss_weight": 2.0,
                "epochs": epochs,
                "repeats": repeats,
                "target_steps": target_steps,
                "output_name": output_name,
            }

        manifest_core = {
            "version": 1,
            "mode": mode,
            "output_name": output_name,
            "starting_lora_path": starting_lora_path,
            "replay_cropped_dir": replay_cropped_dir,
            "replay_ratio": 0.35 if (mode == "continue" and replay_cropped_dir) else 0.0,
            "pairs": manifest_pairs,
            "unpaired_up": manifest_unpaired_up,
            "skipped_unpaired_down": skipped_unpaired_down,
        }
        manifest_hash = hashlib.sha256(
            json.dumps(manifest_core, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

        manifest = {
            **manifest_core,
            "manifest_hash": manifest_hash,
            "warnings": warnings,
            "counts": {
                "pairs": len(manifest_pairs),
                "unpaired_up": len(manifest_unpaired_up),
                "total_items": num_items,
                "skipped_unpaired_down": skipped_unpaired_down,
            },
            "recommended_overrides": recommended_overrides,
            "created_at": _utc_now_iso(),
        }

        manifest_path = dirs["base"] / "preference_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        project_data = {
            "slug": slug,
            "name": raw_name,
            "trigger_word": slug,
            "training_goal": "person",
            "model_family": model_family or "sdxl",
            "base_model_path": base_model_path or str(paths["checkpoints"] / DEFAULT_CHECKPOINT["filename"]),
            "vae_mode": "baked",
            "vae_path": "",
            "resolution_width": 832,
            "resolution_height": 1152,
            "preference_manifest_path": str(manifest_path),
            "preference_mode": mode,
            "preference_output_name": output_name,
            "preference_overrides": recommended_overrides,
            "training_overrides": {
                k: v
                for k, v in recommended_overrides.items()
                if k not in ("target_steps", "replay_ratio", "starting_lora_path", "output_name")
            },
            "created_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
        }
        saved_project = project_store.save_project(slug, project_data)

        return {
            "project_id": slug,
            "slug": slug,
            "project": saved_project,
            "manifest_path": str(manifest_path),
            "manifest": manifest,
            "warnings": warnings,
            "recommended_overrides": recommended_overrides,
            "summary": {
                "mode": mode,
                "output_name": output_name,
                "pairs": len(manifest_pairs),
                "unpaired_up": len(manifest_unpaired_up),
                "skipped_unpaired_down": skipped_unpaired_down,
                "has_dpo": has_dpo,
                "has_replay": bool(mode == "continue" and replay_cropped_dir),
            },
        }


preference_store = PreferenceStore()
