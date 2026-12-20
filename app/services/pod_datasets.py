"""Local Pod Dataset Snapshots (/workspace/plinth/datasets/) for instant bit-for-bit A/B runs."""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from app.config import ALLOWED_IMAGE_EXTENSIONS, get_paths
from app.services.gpu import detect_gpu
from app.services.imaging import (
    build_dataset_manifest_v2,
    compute_blur_score,
    compute_dataset_sha256,
    compute_dhash,
    compute_file_sha256,
    compute_text_sha256,
    extract_manifest_project_settings,
)
from app.services.training_plan import calculate_training_plan, evaluate_dataset_readiness
from app.state import project_store, slugify_project_name


def sanitize_snapshot_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip()).strip("_").lower()
    return slug or "dataset_snapshot"


def _datasets_root() -> Path:
    root = get_paths()["datasets"]
    root.mkdir(parents=True, exist_ok=True)
    return root


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _snapshot_dir(snapshot_slug: str) -> Path:
    safe = Path(snapshot_slug).name
    if not safe or safe in (".", "..") or "/" in snapshot_slug or "\\" in snapshot_slug:
        raise ValueError("Invalid snapshot name.")
    root = _datasets_root().resolve()
    target = (root / safe).resolve()
    if target.parent != root:
        raise ValueError("Invalid snapshot path.")
    return target


def list_pod_snapshots() -> list[dict[str, Any]]:
    """Return metadata for all saved local pod dataset snapshots."""
    root = _datasets_root()
    snapshots: list[dict[str, Any]] = []
    if not root.exists():
        return snapshots

    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        manifest_path = entry / "dataset_manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        proj = manifest.get("project") if isinstance(manifest.get("project"), dict) else {}
        ds_dir = entry / "dataset"
        total_bytes = 0
        if ds_dir.is_dir():
            for f in ds_dir.iterdir():
                if f.is_file():
                    try:
                        total_bytes += f.stat().st_size
                    except OSError:
                        pass

        sha = str(manifest.get("dataset_sha256") or "")
        images = manifest.get("images") or []
        snapshots.append(
            {
                "slug": entry.name,
                "name": manifest.get("snapshot_name") or proj.get("name") or entry.name,
                "created_at": manifest.get("exported_at") or "",
                "image_count": int(manifest.get("image_count") or len(images)),
                "captions_count": int(
                    manifest.get("captions_count")
                    or sum(1 for im in images if (im.get("caption_raw") or "").strip())
                ),
                "trigger_word": proj.get("trigger_word") or manifest.get("trigger_word") or "",
                "training_goal": proj.get("training_goal") or manifest.get("training_goal") or "person",
                "model_family": proj.get("model_family") or manifest.get("model_family") or "pony",
                "target_width": int(proj.get("target_width") or manifest.get("target_width") or 832),
                "target_height": int(proj.get("target_height") or manifest.get("target_height") or 1152),
                "total_size_mb": round(total_bytes / (1024 * 1024), 2),
                "dataset_sha256": sha,
                "short_hash": sha[:8] if sha else "",
            }
        )

    snapshots.sort(key=lambda s: s.get("created_at", ""), reverse=True)
    return snapshots


def save_project_to_pod(
    project: dict[str, Any],
    subset_dir: Path,
    snapshot_name: Optional[str] = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Save a project's active cropped dataset + captions + settings as a local pod snapshot."""
    raw_name = (snapshot_name or project.get("name") or project.get("slug") or "snapshot").strip()
    slug = sanitize_snapshot_slug(raw_name)
    root = _datasets_root()
    target_dir = _snapshot_dir(slug)

    if target_dir.exists() and not overwrite:
        # Auto-version with short timestamp if not overwriting
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        slug = f"{slug}_{stamp}"
        target_dir = _snapshot_dir(slug)

    manifest, active_items = build_dataset_manifest_v2(project, subset_dir)
    if not active_items:
        raise ValueError("No cropped images found. Apply crops first before saving to pod.")

    manifest["snapshot_name"] = raw_name
    manifest["snapshot_slug"] = slug

    staging_dir = root / f".{slug}.{uuid.uuid4().hex[:6]}.tmp"
    ds_dir = staging_dir / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)

    try:
        for _img, img_path, caption_raw in active_items:
            _link_or_copy(img_path, ds_dir / img_path.name)
            if caption_raw:
                (ds_dir / f"{img_path.stem}.txt").write_text(
                    caption_raw + "\n", encoding="utf-8"
                )

        (staging_dir / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if target_dir.exists():
            shutil.rmtree(target_dir)
        staging_dir.rename(target_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return {
        "slug": slug,
        "name": raw_name,
        "path": str(target_dir),
        "image_count": manifest["image_count"],
        "captions_count": manifest["captions_count"],
        "dataset_sha256": manifest["dataset_sha256"],
        "short_hash": manifest["dataset_sha256"][:8],
    }


def _copy_snapshot_into_dirs(
    snap_dir: Path,
    raw_dir: Path,
    subset_dir: Path,
    existing_filenames: Optional[set[str]] = None,
) -> dict[str, Any]:
    manifest_path = snap_dir / "dataset_manifest.json"
    ds_dir = snap_dir / "dataset"
    if not manifest_path.is_file() or not ds_dir.is_dir():
        raise FileNotFoundError("Pod snapshot is incomplete or missing dataset_manifest.json.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    subset_dir.mkdir(parents=True, exist_ok=True)

    used_names: set[str] = {n.lower() for n in (existing_filenames or set())}
    for d in (raw_dir, subset_dir):
        for f in d.iterdir():
            if f.is_file() and f.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                used_names.add(f.name.lower())

    records: list[dict[str, Any]] = []
    hash_entries: list[tuple[str, str, str]] = []
    mismatches: list[str] = []

    manifest_images = manifest.get("images") or []
    for m_item in manifest_images:
        fname = Path(str(m_item.get("cropped_filename") or "")).name
        if not fname:
            continue
        src_img = ds_dir / fname
        if not src_img.is_file():
            mismatches.append(f"Missing file: {fname}")
            continue

        # Allocate collision-free name if importing into non-empty project
        final_name = fname
        if final_name.lower() in used_names:
            stem = Path(fname).stem
            suffix = Path(fname).suffix.lower()
            idx = 2
            while f"{stem}_{idx}{suffix}".lower() in used_names:
                idx += 1
            final_name = f"{stem}_{idx}{suffix}"
        used_names.add(final_name.lower())

        dst_sub = subset_dir / final_name
        dst_raw = raw_dir / final_name
        _link_or_copy(src_img, dst_sub)
        _link_or_copy(dst_sub, dst_raw)

        src_txt = ds_dir / f"{src_img.stem}.txt"
        caption_raw = ""
        if src_txt.is_file():
            caption_raw = src_txt.read_text(encoding="utf-8", errors="replace").strip()
        if not caption_raw:
            caption_raw = (m_item.get("caption_raw") or "").strip()
        if caption_raw:
            (subset_dir / f"{dst_sub.stem}.txt").write_text(
                caption_raw + "\n", encoding="utf-8"
            )

        img_sha = compute_file_sha256(dst_sub)
        cap_sha = compute_text_sha256(caption_raw)
        hash_entries.append((fname, img_sha, cap_sha))

        if m_item.get("image_sha256") and m_item["image_sha256"] != img_sha:
            mismatches.append(fname)
        if m_item.get("caption_sha256") and m_item["caption_sha256"] != cap_sha:
            mismatches.append(f"{fname} (caption)")

        with Image.open(dst_sub) as im:
            w, h = im.size
            blur = compute_blur_score(im)
            dh = compute_dhash(im)

        records.append(
            {
                "id": uuid.uuid4().hex[:10],
                "original_filename": m_item.get("original_filename") or fname,
                "raw_filename": final_name,
                "width": w,
                "height": h,
                "cropped_width": int(m_item.get("cropped_width") or w),
                "cropped_height": int(m_item.get("cropped_height") or h),
                "blur_score": blur,
                "is_blurry": False,
                "is_low_res": False,
                "dhash": f"{dh:016x}",
                "duplicate_of": None,
                "crop": m_item.get("crop") or {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                "target_width": int(m_item.get("target_width") or w),
                "target_height": int(m_item.get("target_height") or h),
                "upscale_warning": False,
                "warnings": [],
                "cropped": True,
                "cropped_filename": final_name,
                "image_sha256": img_sha,
                "caption_sentence": m_item.get("caption_sentence", ""),
                "caption_tags": list(m_item.get("caption_tags") or []),
                "caption_raw": caption_raw,
            }
        )

    computed_sha = compute_dataset_sha256(hash_entries)
    expected_sha = manifest.get("dataset_sha256")
    verified: Optional[bool] = None
    if expected_sha:
        verified = (computed_sha == expected_sha) and not mismatches

    return {
        "imported_count": len(records),
        "captions_count": sum(1 for r in records if r["caption_raw"]),
        "manifest": manifest,
        "project_settings": extract_manifest_project_settings(manifest),
        "dataset_sha256": computed_sha,
        "verified": verified,
        "mismatches": mismatches,
        "images": records,
    }


def clone_pod_snapshot_to_project(
    snapshot_slug: str,
    new_project_name: Optional[str] = None,
    training_engine: Optional[str] = None,
) -> dict[str, Any]:
    """Clone a saved pod snapshot into a brand-new ready-to-train project in <1 second."""
    snap_dir = _snapshot_dir(snapshot_slug)
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Pod snapshot '{snapshot_slug}' not found.")

    manifest = json.loads((snap_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    settings = extract_manifest_project_settings(manifest)
    base_name = (new_project_name or "").strip() or f"{manifest.get('snapshot_name') or snapshot_slug}_run"

    # Ensure unique project slug so we never overwrite an existing project
    candidate_name = base_name
    slug = slugify_project_name(candidate_name)
    idx = 2
    while project_store.load_project(slug) is not None:
        candidate_name = f"{base_name}_{idx}"
        slug = slugify_project_name(candidate_name)
        idx += 1

    payload: dict[str, Any] = {
        "name": candidate_name,
        "trigger_word": settings.get("trigger_word") or "ohwx woman",
        "model_family": settings.get("model_family") or "pony",
        "training_goal": settings.get("training_goal") or "person",
        "focus_note": settings.get("focus_note") or "",
        "base_model_path": settings.get("base_model_path") or "",
        "vae_mode": settings.get("vae_mode") or "baked",
        "vae_path": settings.get("vae_path") or "",
        "target_width": int(settings.get("target_width") or 832),
        "target_height": int(settings.get("target_height") or 1152),
        "use_pony_score_tags": bool(settings.get("use_pony_score_tags", False)),
        "keep_full_resolution": bool(settings.get("keep_full_resolution", False)),
        "training_engine": training_engine or settings.get("training_engine") or "kohya",
    }
    project = project_store.create_or_update_project(payload)
    if settings.get("tags_only_captions") is not None:
        project["tags_only_captions"] = bool(settings["tags_only_captions"])
    if settings.get("training_overrides"):
        project["training_overrides"] = dict(settings["training_overrides"])
    if settings.get("sample_prompts"):
        project["sample_prompts"] = list(settings["sample_prompts"])

    img_count = max(1, int(manifest.get("image_count") or len(manifest.get("images") or [])))
    gpu = detect_gpu()
    plan = calculate_training_plan(
        project=project,
        image_count=img_count,
        gpu_info=gpu,
        overrides=project.get("training_overrides"),
    )
    dirs = project_store.ensure_project_dirs(project["slug"])
    subset_dir = project_store.get_cropped_subset_dir(
        project["slug"], int(plan["repeats"]), project.get("trigger_word", "ohwx")
    )

    result = _copy_snapshot_into_dirs(snap_dir, dirs["raw"], subset_dir)
    project["images"] = result["images"]
    project["cropped_dir"] = str(subset_dir)
    project["dataset_sha256"] = result["dataset_sha256"]
    orientations = {
        "landscape" if (im.get("cropped_width", 1) > im.get("cropped_height", 1)) else "portrait"
        for im in result["images"]
        if im.get("cropped_width") != im.get("cropped_height")
    }
    project["mixed_orientations"] = len(orientations) > 1
    project = project_store.save_project(project["slug"], project)

    readiness = evaluate_dataset_readiness(project.get("training_goal", "person"), len(result["images"]))
    return {
        "ok": True,
        "project": project,
        "imported_count": result["imported_count"],
        "captions_count": result["captions_count"],
        "dataset_sha256": result["dataset_sha256"],
        "verified": result["verified"],
        "readiness": readiness,
    }


def import_pod_snapshot_into_project(
    snapshot_slug: str,
    project: dict[str, Any],
    apply_project_settings: bool = True,
) -> dict[str, Any]:
    """Pull a pod snapshot into an existing project."""
    snap_dir = _snapshot_dir(snapshot_slug)
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Pod snapshot '{snapshot_slug}' not found.")

    manifest = json.loads((snap_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    settings = extract_manifest_project_settings(manifest)

    if apply_project_settings and settings:
        for k in (
            "trigger_word",
            "model_family",
            "training_goal",
            "focus_note",
            "target_width",
            "target_height",
            "use_pony_score_tags",
            "tags_only_captions",
            "keep_full_resolution",
            "training_overrides",
            "sample_prompts",
            "vae_mode",
            "vae_path",
            "training_engine",
        ):
            if k in settings and settings[k] is not None:
                project[k] = settings[k]

    existing_images = list(project.get("images", []))
    dirs = project_store.ensure_project_dirs(project["slug"])
    existing_cropped = project.get("cropped_dir")
    if existing_images and existing_cropped and Path(existing_cropped).exists():
        subset_dir = Path(existing_cropped)
    else:
        img_count = max(1, int(manifest.get("image_count") or len(manifest.get("images") or [])))
        gpu = detect_gpu()
        plan = calculate_training_plan(
            project=project,
            image_count=img_count,
            gpu_info=gpu,
            overrides=project.get("training_overrides"),
        )
        subset_dir = project_store.get_cropped_subset_dir(
            project["slug"], int(plan["repeats"]), project.get("trigger_word", "ohwx")
        )

    existing_names = {
        str(im.get("cropped_filename") or im.get("raw_filename") or "")
        for im in existing_images
    }
    result = _copy_snapshot_into_dirs(snap_dir, dirs["raw"], subset_dir, existing_filenames=existing_names)
    all_images = existing_images + result["images"]
    project["images"] = all_images
    project["cropped_dir"] = str(subset_dir)
    if not existing_images:
        project["dataset_sha256"] = result["dataset_sha256"]
    orientations = {
        "landscape" if (im.get("cropped_width", 1) > im.get("cropped_height", 1)) else "portrait"
        for im in all_images
        if im.get("cropped_width") != im.get("cropped_height")
    }
    project["mixed_orientations"] = len(orientations) > 1
    project = project_store.save_project(project["slug"], project)
    readiness = evaluate_dataset_readiness(project.get("training_goal", "person"), len(all_images))

    return {
        "ok": True,
        "project": project,
        "imported_count": result["imported_count"],
        "captions_count": result["captions_count"],
        "dataset_sha256": result["dataset_sha256"],
        "verified": result["verified"],
        "images": all_images,
        "readiness": readiness,
    }


def delete_pod_snapshot(snapshot_slug: str) -> dict[str, Any]:
    snap_dir = _snapshot_dir(snapshot_slug)
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Pod snapshot '{snapshot_slug}' not found.")
    shutil.rmtree(snap_dir)
    return {"ok": True, "deleted": snapshot_slug}
