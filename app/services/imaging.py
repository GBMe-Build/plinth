"""Image quality checks, aspect-locked cropping, and Dataset ZIP export/import."""

from __future__ import annotations

import io
import json
import uuid
import zipfile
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


def export_dataset_zip(project: dict[str, Any], subset_dir: Path) -> bytes:
    """Bundle cropped images, .txt captions, and manifest into a reusable Dataset ZIP."""
    buf = io.BytesIO()
    manifest = {
        "format": "sdxl-lora-studio-dataset-v1",
        "project_name": project.get("name", ""),
        "trigger_word": project.get("trigger_word", ""),
        "model_family": project.get("model_family", "pony"),
        "training_goal": project.get("training_goal", "person"),
        "focus_note": project.get("focus_note", ""),
        "target_width": project.get("target_width", 832),
        "target_height": project.get("target_height", 1152),
        "images": [
            {
                "id": img.get("id"),
                "cropped_filename": img.get("cropped_filename"),
                "target_width": img.get("target_width"),
                "target_height": img.get("target_height"),
                "caption_sentence": img.get("caption_sentence", ""),
                "caption_tags": img.get("caption_tags", []),
                "caption_raw": img.get("caption_raw", ""),
            }
            for img in project.get("images", [])
            if img.get("cropped") and img.get("cropped_filename")
        ],
    }

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("dataset_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        if subset_dir.exists():
            for file in sorted(subset_dir.iterdir()):
                if not file.is_file():
                    continue
                if file.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS or file.suffix.lower() == ".txt":
                    zf.write(file, arcname=f"dataset/{file.name}")

    return buf.getvalue()


def import_dataset_zip(
    zip_bytes: bytes,
    raw_dir: Path,
    subset_dir: Path,
) -> dict[str, Any]:
    """Import a previously exported Dataset ZIP (cropped images + .txt captions)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    subset_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {}
    extracted_images: dict[str, Path] = {}
    extracted_captions: dict[str, str] = {}

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if not name or name.startswith(".") or "__MACOSX" in info.filename:
                continue

            if name == "dataset_manifest.json":
                try:
                    manifest = json.loads(zf.read(info).decode("utf-8"))
                except Exception:
                    manifest = {}
                continue

            suffix = Path(name).suffix.lower()
            if suffix in ALLOWED_IMAGE_EXTENSIONS:
                data = zf.read(info)
                stem = Path(name).stem
                safe_name = f"{stem}{suffix}"
                raw_path = raw_dir / safe_name
                sub_path = subset_dir / safe_name
                raw_path.write_bytes(data)
                sub_path.write_bytes(data)
                extracted_images[stem] = sub_path
            elif suffix == ".txt":
                stem = Path(name).stem
                text = zf.read(info).decode("utf-8", errors="replace").strip()
                extracted_captions[stem] = text
                (subset_dir / f"{stem}.txt").write_text(text, encoding="utf-8")

    manifest_by_file = {
        Path(item.get("cropped_filename", "")).stem: item
        for item in manifest.get("images", [])
        if item.get("cropped_filename")
    }

    records: list[dict[str, Any]] = []
    existing_hashes: dict[str, int] = {}

    for stem, sub_path in sorted(extracted_images.items()):
        img_id = uuid.uuid4().hex[:10]
        with Image.open(sub_path) as im:
            w, h = im.size
            blur = compute_blur_score(im)
            dh = compute_dhash(im)

        existing_hashes[img_id] = dh
        caption_raw = extracted_captions.get(stem, "")
        m_item = manifest_by_file.get(stem, {})
        records.append(
            {
                "id": img_id,
                "original_filename": sub_path.name,
                "raw_filename": sub_path.name,
                "width": w,
                "height": h,
                "blur_score": blur,
                "is_blurry": False,
                "is_low_res": False,
                "dhash": f"{dh:016x}",
                "duplicate_of": None,
                "crop": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                "target_width": w,
                "target_height": h,
                "upscale_warning": False,
                "warnings": [],
                "cropped": True,
                "cropped_filename": sub_path.name,
                "caption_sentence": m_item.get("caption_sentence", ""),
                "caption_tags": m_item.get("caption_tags", []),
                "caption_raw": caption_raw or m_item.get("caption_raw", ""),
            }
        )

    return {
        "imported_count": len(records),
        "captions_count": sum(1 for r in records if r["caption_raw"]),
        "manifest": manifest,
        "images": records,
    }
