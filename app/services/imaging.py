"""Image quality checks, aspect-locked cropping, and Dataset ZIP export/import."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageFilter, ImageOps, ImageStat

from app.config import ALLOWED_IMAGE_EXTENSIONS


def snap_to_64(value: int, min_val: int = 256, max_val: int = 2048) -> int:
    """Snap a pixel dimension to the nearest multiple of 64 within SDXL bounds."""
    clamped = max(min_val, min(max_val, int(value)))
    snapped = int(round(clamped / 64.0) * 64)
    return max(min_val, min(max_val, snapped))


def compute_auto_center_crop(
    orig_w: int, orig_h: int, target_w: int, target_h: int
) -> dict[str, float]:
    """Compute a centered normalized crop box matching the target aspect ratio."""
    if orig_w <= 0 or orig_h <= 0 or target_w <= 0 or target_h <= 0:
        return {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}

    src_ratio = orig_w / orig_h
    tgt_ratio = target_w / target_h

    if src_ratio > tgt_ratio:
        # Source is wider than target -> crop width
        crop_w = tgt_ratio / src_ratio
        crop_h = 1.0
        x = (1.0 - crop_w) / 2.0
        y = 0.0
    else:
        # Source is taller than target -> crop height (bias slightly upward for portraits)
        crop_w = 1.0
        crop_h = src_ratio / tgt_ratio
        x = 0.0
        y = (1.0 - crop_h) / 2.0

    return {
        "x": round(max(0.0, min(1.0, x)), 6),
        "y": round(max(0.0, min(1.0, y)), 6),
        "w": round(max(0.01, min(1.0, crop_w)), 6),
        "h": round(max(0.01, min(1.0, crop_h)), 6),
    }


def orientation_target(
    orig_w: int, orig_h: int, project_w: int, project_h: int
) -> tuple[int, int]:
    """Pick the target size matching the photo's own orientation.

    Landscape photos (wider than tall) get the landscape target
    (long side x short side), portrait photos get the portrait target.
    Square photos, or a square project resolution, keep the project default.
    """
    if project_w == project_h or orig_w == orig_h:
        return project_w, project_h
    long_side, short_side = max(project_w, project_h), min(project_w, project_h)
    if orig_w > orig_h:
        return long_side, short_side
    return short_side, long_side


def check_upscale_warning(
    orig_w: int,
    orig_h: int,
    crop_w_norm: float,
    crop_h_norm: float,
    target_w: int,
    target_h: int,
) -> dict[str, Any]:
    """Check whether cropping and resizing would upscale a smaller source region."""
    crop_px_w = int(round(orig_w * crop_w_norm))
    crop_px_h = int(round(orig_h * crop_h_norm))
    upscales = crop_px_w < target_w or crop_px_h < target_h
    scale_factor = max(
        target_w / max(1, crop_px_w),
        target_h / max(1, crop_px_h),
    )
    return {
        "upscale_warning": upscales,
        "crop_pixel_width": crop_px_w,
        "crop_pixel_height": crop_px_h,
        "scale_factor": round(scale_factor, 2),
    }


def compute_blur_score(img: Image.Image) -> float:
    """Estimate sharpness via Laplacian kernel variance on a normalized grayscale copy."""
    gray = img.convert("L")
    gray.thumbnail((512, 512), Image.Resampling.BILINEAR)
    laplacian = ImageFilter.Kernel(
        size=(3, 3),
        kernel=(0, 1, 0, 1, -4, 1, 0, 1, 0),
        scale=1,
        offset=128,
    )
    edges = gray.filter(laplacian)
    # Trim 2px border so kernel boundary clamping doesn't skew variance
    if edges.width > 8 and edges.height > 8:
        edges = edges.crop((2, 2, edges.width - 2, edges.height - 2))
    stat = ImageStat.Stat(edges)
    variance = float(stat.var[0])
    return round(variance, 2)


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit perceptual difference hash (dHash) for near-duplicate checks."""
    resized = img.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.BILINEAR
    )
    pixels = list(resized.tobytes())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            left = pixels[row_start + col]
            right = pixels[row_start + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two integer perceptual hashes."""
    return (hash_a ^ hash_b).bit_count()


def analyze_image(
    image_path: Path,
    image_id: str,
    original_filename: str,
    existing_hashes: dict[str, int],
    target_w: int,
    target_h: int,
    blur_threshold: float = 18.0,
    duplicate_threshold: int = 6,
) -> dict[str, Any]:
    """Inspect an uploaded image for dimensions, sharpness, low-res, and near-duplicates."""
    with Image.open(image_path) as raw:
        img = ImageOps.exif_transpose(raw)
        width, height = img.size
        blur_score = compute_blur_score(img)
        dhash = compute_dhash(img)

    is_blurry = blur_score < blur_threshold
    is_low_res = min(width, height) < 512 or (width < target_w and height < target_h)

    duplicate_of: Optional[str] = None
    best_dist = 999
    for other_id, other_hash in existing_hashes.items():
        if other_id == image_id:
            continue
        dist = hamming_distance(dhash, other_hash)
        if dist <= duplicate_threshold and dist < best_dist:
            best_dist = dist
            duplicate_of = other_id

    target_w, target_h = orientation_target(width, height, target_w, target_h)
    default_crop = compute_auto_center_crop(width, height, target_w, target_h)
    upscale_info = check_upscale_warning(
        width, height, default_crop["w"], default_crop["h"], target_w, target_h
    )

    warnings: list[str] = []
    if is_low_res:
        warnings.append(f"Low resolution ({width}×{height})")
    if is_blurry:
        warnings.append(f"May be blurry (sharpness {blur_score:.1f})")
    if duplicate_of:
        warnings.append("Near-duplicate of another uploaded photo")
    if upscale_info["upscale_warning"]:
        warnings.append(
            f"Crop area ({upscale_info['crop_pixel_width']}×{upscale_info['crop_pixel_height']}) "
            f"is smaller than target ({target_w}×{target_h})"
        )

    return {
        "id": image_id,
        "original_filename": original_filename,
        "raw_filename": image_path.name,
        "width": width,
        "height": height,
        "blur_score": blur_score,
        "is_blurry": is_blurry,
        "is_low_res": is_low_res,
        "dhash": f"{dhash:016x}",
        "duplicate_of": duplicate_of,
        "crop": default_crop,
        "target_width": target_w,
        "target_height": target_h,
        "upscale_warning": upscale_info["upscale_warning"],
        "warnings": warnings,
        "cropped": False,
        "cropped_filename": "",
        "caption_sentence": "",
        "caption_tags": [],
        "caption_raw": "",
    }


def auto_match_image_orientations(images: list[dict[str, Any]]) -> int:
    """Set centered max-fit landscape (1152x832) or portrait (832x1152) crops from natural dimensions."""
    updated = 0
    for img in images:
        orig_w = int(img.get("width") or 0)
        orig_h = int(img.get("height") or 0)
        if orig_w <= 0 or orig_h <= 0:
            continue
        if orig_w >= orig_h:
            tw, th = 1152, 832
        else:
            tw, th = 832, 1152
        crop = compute_auto_center_crop(orig_w, orig_h, tw, th)
        upscale_info = check_upscale_warning(orig_w, orig_h, crop["w"], crop["h"], tw, th)
        img["target_width"] = tw
        img["target_height"] = th
        img["crop"] = crop
        img["upscale_warning"] = upscale_info["upscale_warning"]
        updated += 1
    return updated


def apply_crop_and_save(
    src_path: Path,
    dest_path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    target_w: int,
    target_h: int,
    output_format: str = "png",
    keep_full_resolution: bool = False,
) -> dict[str, Any]:
    """Crop source image by normalized rectangle, optionally keeping full cropped resolution."""
    snapped_w = snap_to_64(target_w)
    snapped_h = snap_to_64(target_h)

    with Image.open(src_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        orig_w, orig_h = img.size

        left = max(0, min(orig_w - 1, int(round(x * orig_w))))
        top = max(0, min(orig_h - 1, int(round(y * orig_h))))
        right = max(left + 1, min(orig_w, int(round((x + w) * orig_w))))
        bottom = max(top + 1, min(orig_h, int(round((y + h) * orig_h))))

        upscale_info = check_upscale_warning(
            orig_w,
            orig_h,
            (right - left) / max(1, orig_w),
            (bottom - top) / max(1, orig_h),
            snapped_w,
            snapped_h,
        )

        cropped = img.crop((left, top, right, bottom))
        if keep_full_resolution:
            out_img = cropped
            out_w, out_h = cropped.size
            upscale_warning = False
        else:
            out_img = cropped.resize((snapped_w, snapped_h), Image.Resampling.LANCZOS)
            out_w, out_h = snapped_w, snapped_h
            upscale_warning = upscale_info["upscale_warning"]

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if output_format.lower() in ("jpg", "jpeg"):
            out_img.save(dest_path, format="JPEG", quality=95, subsampling=0)
        else:
            out_img.save(dest_path, format="PNG", optimize=True)

    return {
        "path": str(dest_path),
        "filename": dest_path.name,
        "width": out_w,
        "height": out_h,
        "upscale_warning": upscale_warning,
        "crop_pixel_width": upscale_info["crop_pixel_width"],
        "crop_pixel_height": upscale_info["crop_pixel_height"],
        "keep_full_resolution": keep_full_resolution,
    }

MAX_ZIP_MEMBERS = 5000
MAX_ZIP_UNCOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024  # 4 GB zip-bomb guard


def compute_file_sha256(path: Path) -> str:
    """Stream SHA-256 hex digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_text_sha256(text: str) -> str:
    """Return SHA-256 hex digest of UTF-8 normalized caption text."""
    return hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()


def compute_dataset_sha256(entries: list[tuple[str, str, str]]) -> str:
    """Deterministic dataset digest over sorted (filename, image_sha256, caption_sha256)."""
    h = hashlib.sha256()
    for fname, img_hash, cap_hash in sorted(entries, key=lambda x: x[0]):
        h.update(f"{fname}|{img_hash}|{cap_hash}\n".encode("utf-8"))
    return h.hexdigest()


def _extract_tags_from_raw(raw_caption: str) -> list[str]:
    """Best-effort tag list parser for manifest-less Kohya .txt captions."""
    if not raw_caption:
        return []
    parts = [p.strip() for p in raw_caption.split(",") if p.strip()]
    # If it looks like comma-separated tags (more than 1 part, mostly short phrases)
    if len(parts) >= 2:
        return parts
    return []


def build_dataset_manifest_v2(
    project: dict[str, Any],
    subset_dir: Path,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], Path, str]]]:
    """Build a plinth-dataset-v2 manifest strictly from active cropped project images.

    Returns (manifest_dict, active_items) where each active item is
    (image_record, disk_image_path, resolved_caption_raw).
    """
    active_items: list[tuple[dict[str, Any], Path, str]] = []
    manifest_images: list[dict[str, Any]] = []
    hash_entries: list[tuple[str, str, str]] = []

    for img in project.get("images", []):
        if not img.get("cropped") or not img.get("cropped_filename"):
            continue
        fname = Path(str(img["cropped_filename"])).name
        img_path = subset_dir / fname
        if not img_path.is_file():
            continue

        txt_path = subset_dir / f"{img_path.stem}.txt"
        caption_raw = (img.get("caption_raw") or "").strip()
        if not caption_raw and txt_path.is_file():
            caption_raw = txt_path.read_text(encoding="utf-8", errors="replace").strip()

        img_sha = compute_file_sha256(img_path)
        cap_sha = compute_text_sha256(caption_raw)
        hash_entries.append((fname, img_sha, cap_sha))
        active_items.append((img, img_path, caption_raw))

        manifest_images.append(
            {
                "id": img.get("id"),
                "cropped_filename": fname,
                "original_filename": img.get("original_filename") or fname,
                "image_sha256": img_sha,
                "caption_sha256": cap_sha,
                "cropped_width": img.get("cropped_width") or img.get("target_width") or img.get("width"),
                "cropped_height": img.get("cropped_height") or img.get("target_height") or img.get("height"),
                "target_width": img.get("target_width"),
                "target_height": img.get("target_height"),
                "crop": img.get("crop") or {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                "caption_sentence": img.get("caption_sentence", ""),
                "caption_tags": img.get("caption_tags", []),
                "caption_raw": caption_raw,
            }
        )

    dataset_sha256 = compute_dataset_sha256(hash_entries)
    proj_meta = {
        "name": project.get("name", ""),
        "trigger_word": project.get("trigger_word", ""),
        "model_family": project.get("model_family", "pony"),
        "training_goal": project.get("training_goal", "person"),
        "focus_note": project.get("focus_note", ""),
        "target_width": int(project.get("target_width", 832)),
        "target_height": int(project.get("target_height", 1152)),
        "use_pony_score_tags": bool(project.get("use_pony_score_tags", False)),
        "tags_only_captions": bool(project.get("tags_only_captions", False)),
        "keep_full_resolution": bool(project.get("keep_full_resolution", False)),
        "training_overrides": dict(project.get("training_overrides") or {}),
        "sample_prompts": list(project.get("sample_prompts") or []),
        "vae_mode": project.get("vae_mode", "baked"),
        "vae_path": project.get("vae_path", ""),
        "base_model_path": project.get("base_model_path", ""),
        "training_engine": project.get("training_engine", "kohya"),
    }

    manifest: dict[str, Any] = {
        "format": "plinth-dataset-v2",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": dataset_sha256,
        "image_count": len(manifest_images),
        "captions_count": sum(1 for m in manifest_images if m["caption_raw"]),
        "project": proj_meta,
        # Legacy v1 top-level keys retained for backward compatibility
        "project_name": proj_meta["name"],
        "trigger_word": proj_meta["trigger_word"],
        "model_family": proj_meta["model_family"],
        "training_goal": proj_meta["training_goal"],
        "focus_note": proj_meta["focus_note"],
        "target_width": proj_meta["target_width"],
        "target_height": proj_meta["target_height"],
        "images": manifest_images,
    }
    return manifest, active_items


def export_dataset_zip_to_file(
    project: dict[str, Any],
    subset_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    """Stream active cropped images, .txt captions, and plinth-dataset-v2 manifest to a temp ZIP file."""
    manifest, active_items = build_dataset_manifest_v2(project, subset_dir)
    if not active_items:
        raise ValueError("No cropped images found to export. Apply crops first.")

    fd, tmp_name = tempfile.mkstemp(prefix="plinth_dataset_", suffix=".zip")
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with zipfile.ZipFile(tmp_path, "w") as zf:
            zf.writestr(
                "dataset_manifest.json",
                json.dumps(manifest, indent=2, ensure_ascii=False),
                compress_type=zipfile.ZIP_DEFLATED,
            )
            for _img, img_path, caption_raw in active_items:
                # Images are already compressed (PNG/JPG/WEBP); ZIP_STORED avoids wasted CPU
                zf.write(
                    img_path,
                    arcname=f"dataset/{img_path.name}",
                    compress_type=zipfile.ZIP_STORED,
                )
                if caption_raw:
                    zf.writestr(
                        f"dataset/{img_path.stem}.txt",
                        caption_raw + "\n",
                        compress_type=zipfile.ZIP_DEFLATED,
                    )
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return tmp_path, manifest


def export_dataset_zip(project: dict[str, Any], subset_dir: Path) -> bytes:
    """Backward-compatible in-memory wrapper around export_dataset_zip_to_file."""
    tmp_path, _manifest = export_dataset_zip_to_file(project, subset_dir)
    try:
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


def _is_safe_zip_member(filename: str) -> bool:
    """Reject absolute paths, drive prefixes, and parent directory traversal."""
    if not filename or filename.startswith(("/", "\\")):
        return False
    norm = filename.replace("\\", "/")
    parts = norm.split("/")
    if any(p == ".." for p in parts):
        return False
    if parts and ":" in parts[0]:
        return False
    return True


def _allocate_unique_filename(desired_name: str, used_names: set[str]) -> str:
    """Return a collision-free filename preserving extension (e.g. photo_2.png)."""
    p = Path(desired_name)
    stem = p.stem or "image"
    suffix = p.suffix.lower()
    cand = f"{stem}{suffix}"
    idx = 2
    while cand.lower() in used_names:
        cand = f"{stem}_{idx}{suffix}"
        idx += 1
    used_names.add(cand.lower())
    return cand


def extract_manifest_project_settings(manifest: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized project settings from a v2 or v1 dataset manifest."""
    if not isinstance(manifest, dict) or not manifest:
        return {}
    proj = manifest.get("project") if isinstance(manifest.get("project"), dict) else {}
    out: dict[str, Any] = {}

    def _pick(key: str, legacy_key: Optional[str] = None) -> Any:
        if key in proj and proj[key] is not None:
            return proj[key]
        lk = legacy_key or key
        if lk in manifest and manifest[lk] is not None:
            return manifest[lk]
        return None

    for key, legacy in [
        ("trigger_word", None),
        ("model_family", None),
        ("training_goal", None),
        ("focus_note", None),
        ("target_width", None),
        ("target_height", None),
        ("use_pony_score_tags", None),
        ("tags_only_captions", None),
        ("keep_full_resolution", None),
        ("training_overrides", None),
        ("sample_prompts", None),
        ("vae_mode", None),
        ("vae_path", None),
        ("base_model_path", None),
        ("training_engine", None),
    ]:
        val = _pick(key, legacy)
        if val is not None:
            out[key] = val

    return out


def peek_dataset_zip_metadata(zip_path: Path) -> dict[str, Any]:
    """Quickly inspect a dataset ZIP's manifest and image count without extracting files."""
    manifest: dict[str, Any] = {}
    image_count = 0
    total_uncompressed = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBERS:
            raise ValueError(f"Dataset ZIP contains too many entries ({len(infos)} > {MAX_ZIP_MEMBERS}).")
        for info in infos:
            if info.is_dir():
                continue
            if not _is_safe_zip_member(info.filename):
                raise ValueError(f"Unsafe path in ZIP archive: {info.filename}")
            total_uncompressed += max(0, int(info.file_size))
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise ValueError("Dataset ZIP exceeds maximum allowed uncompressed size (4 GB).")
            name = Path(info.filename).name
            if not name or name.startswith(".") or "__MACOSX" in info.filename:
                continue
            if name == "dataset_manifest.json":
                try:
                    manifest = json.loads(zf.read(info).decode("utf-8"))
                except Exception:
                    manifest = {}
            elif Path(name).suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                image_count += 1

    return {
        "manifest": manifest,
        "image_count": image_count,
        "project_settings": extract_manifest_project_settings(manifest),
    }


def import_dataset_zip_file(
    zip_path: Path,
    raw_dir: Path,
    subset_dir: Path,
    existing_filenames: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Stream-import a Dataset ZIP from disk with collision safety, .txt writeback, and SHA-256 verification."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    subset_dir.mkdir(parents=True, exist_ok=True)

    used_names: set[str] = {n.lower() for n in (existing_filenames or set())}
    for d in (raw_dir, subset_dir):
        if d.exists():
            for f in d.iterdir():
                if f.is_file() and f.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                    used_names.add(f.name.lower())

    manifest: dict[str, Any] = {}
    # Keyed by (parent_dir_posix, stem) -> caption text so nested dirs don't collide
    captions_by_rel_stem: dict[tuple[str, str], str] = {}
    image_infos: list[tuple[zipfile.ZipInfo, str, str]] = []  # (info, parent_posix, basename)

    total_uncompressed = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBERS:
            raise ValueError(f"Dataset ZIP contains too many entries ({len(infos)} > {MAX_ZIP_MEMBERS}).")

        for info in infos:
            if info.is_dir():
                continue
            if not _is_safe_zip_member(info.filename):
                raise ValueError(f"Unsafe path in ZIP archive: {info.filename}")
            total_uncompressed += max(0, int(info.file_size))
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise ValueError("Dataset ZIP exceeds maximum allowed uncompressed size (4 GB).")

            norm = info.filename.replace("\\", "/")
            if "__MACOSX" in norm:
                continue
            p = Path(norm)
            name = p.name
            if not name or name.startswith("."):
                continue

            if name == "dataset_manifest.json":
                try:
                    manifest = json.loads(zf.read(info).decode("utf-8"))
                except Exception:
                    manifest = {}
                continue

            parent_posix = p.parent.as_posix()
            suffix = p.suffix.lower()
            if suffix in ALLOWED_IMAGE_EXTENSIONS:
                image_infos.append((info, parent_posix, name))
            elif suffix == ".txt":
                text = zf.read(info).decode("utf-8", errors="replace").strip()
                captions_by_rel_stem[(parent_posix, p.stem)] = text

        manifest_by_exact: dict[str, dict[str, Any]] = {}
        manifest_by_stem: dict[str, dict[str, Any]] = {}
        for item in manifest.get("images", []):
            cf = item.get("cropped_filename")
            if cf:
                cf_name = Path(str(cf)).name
                manifest_by_exact[cf_name.lower()] = item
                manifest_by_stem.setdefault(Path(cf_name).stem.lower(), item)

        records: list[dict[str, Any]] = []
        hash_entries: list[tuple[str, str, str]] = []
        per_file_mismatches: list[str] = []

        for info, parent_posix, orig_basename in sorted(image_infos, key=lambda x: (x[1], x[2])):
            final_name = _allocate_unique_filename(orig_basename, used_names)
            raw_path = raw_dir / final_name
            sub_path = subset_dir / final_name

            # Stream image bytes directly to disk
            with zf.open(info, "r") as src, sub_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            try:
                if raw_path.exists():
                    raw_path.unlink()
                os.link(sub_path, raw_path)
            except OSError:
                shutil.copy2(sub_path, raw_path)

            orig_stem = Path(orig_basename).stem
            m_item = (
                manifest_by_exact.get(orig_basename.lower())
                or manifest_by_stem.get(orig_stem.lower())
                or {}
            )

            caption_raw = captions_by_rel_stem.get((parent_posix, orig_stem), "")
            if not caption_raw:
                caption_raw = (m_item.get("caption_raw") or "").strip()

            # Always write <stem>.txt to subset_dir whenever caption_raw is non-empty
            if caption_raw:
                (subset_dir / f"{sub_path.stem}.txt").write_text(
                    caption_raw + "\n", encoding="utf-8"
                )

            img_sha = compute_file_sha256(sub_path)
            cap_sha = compute_text_sha256(caption_raw)
            hash_entries.append((orig_basename, img_sha, cap_sha))

            expected_img_sha = m_item.get("image_sha256")
            if expected_img_sha and expected_img_sha != img_sha:
                per_file_mismatches.append(orig_basename)
            expected_cap_sha = m_item.get("caption_sha256")
            if expected_cap_sha and expected_cap_sha != cap_sha:
                per_file_mismatches.append(f"{orig_basename} (caption)")

            img_id = uuid.uuid4().hex[:10]
            with Image.open(sub_path) as im:
                w, h = im.size
                blur = compute_blur_score(im)
                dh = compute_dhash(im)

            caption_tags = list(m_item.get("caption_tags") or [])
            if not caption_tags and caption_raw:
                caption_tags = _extract_tags_from_raw(caption_raw)

            records.append(
                {
                    "id": img_id,
                    "original_filename": m_item.get("original_filename") or orig_basename,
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
                    "caption_tags": caption_tags,
                    "caption_raw": caption_raw,
                }
            )

    computed_dataset_sha256 = compute_dataset_sha256(hash_entries)
    expected_dataset_sha256 = manifest.get("dataset_sha256")
    verified: Optional[bool] = None
    if expected_dataset_sha256:
        verified = (computed_dataset_sha256 == expected_dataset_sha256) and not per_file_mismatches

    return {
        "imported_count": len(records),
        "captions_count": sum(1 for r in records if r["caption_raw"]),
        "manifest": manifest,
        "project_settings": extract_manifest_project_settings(manifest),
        "dataset_sha256": computed_dataset_sha256,
        "verified": verified,
        "mismatches": per_file_mismatches,
        "images": records,
    }


def import_dataset_zip(
    zip_bytes: bytes,
    raw_dir: Path,
    subset_dir: Path,
) -> dict[str, Any]:
    """Backward-compatible in-memory wrapper around import_dataset_zip_file."""
    fd, tmp_name = tempfile.mkstemp(prefix="plinth_import_", suffix=".zip")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(zip_bytes)
        return import_dataset_zip_file(tmp_path, raw_dir, subset_dir)
    finally:
        tmp_path.unlink(missing_ok=True)
