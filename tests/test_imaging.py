"""Unit tests for cropping, snapping, quality checks, and Dataset ZIP round-trips."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from app.services.imaging import (
    analyze_image,
    apply_crop_and_save,
    check_upscale_warning,
    compute_auto_center_crop,
    compute_blur_score,
    compute_dhash,
    export_dataset_zip,
    hamming_distance,
    import_dataset_zip,
    snap_to_64,
)


def test_snap_to_64():
    assert snap_to_64(832) == 832
    assert snap_to_64(1152) == 1152
    assert snap_to_64(850) == 832
    assert snap_to_64(870) == 896
    assert snap_to_64(100) == 256
    assert snap_to_64(4000) == 2048


def test_auto_center_crop_and_orientation_flip():
    portrait_crop = compute_auto_center_crop(2000, 2000, 832, 1152)
    landscape_crop = compute_auto_center_crop(2000, 2000, 1152, 832)

    assert portrait_crop["w"] < portrait_crop["h"]
    assert landscape_crop["w"] > landscape_crop["h"]
    assert abs((portrait_crop["w"] / portrait_crop["h"]) - (832 / 1152)) < 0.01
    assert abs((landscape_crop["w"] / landscape_crop["h"]) - (1152 / 832)) < 0.01


def test_upscale_warning():
    warn_small = check_upscale_warning(600, 800, 1.0, 1.0, 832, 1152)
    assert warn_small["upscale_warning"] is True
    assert warn_small["scale_factor"] > 1.0

    ok_large = check_upscale_warning(1600, 2400, 0.8, 0.8, 832, 1152)
    assert ok_large["upscale_warning"] is False


def test_blur_and_duplicate_detection(tmp_path: Path):
    sharp = Image.new("RGB", (1024, 1024), (255, 255, 255))
    draw = ImageDraw.Draw(sharp)
    for i in range(0, 1024, 32):
        draw.line([(i, 0), (i, 1024)], fill=(0, 0, 0), width=4)
        draw.line([(0, i), (1024, i)], fill=(0, 0, 0), width=4)

    blurry = sharp.filter(ImageFilter.GaussianBlur(radius=18))
    assert compute_blur_score(sharp) > compute_blur_score(blurry)
    assert compute_blur_score(blurry) < 18.0

    p1 = tmp_path / "img1.png"
    p2 = tmp_path / "img2.png"
    sharp.save(p1)
    sharp.save(p2)

    h1 = compute_dhash(sharp)
    assert hamming_distance(h1, compute_dhash(sharp)) == 0

    rec1 = analyze_image(p1, "id1", "img1.png", {}, 832, 1152)
    rec2 = analyze_image(p2, "id2", "img2.png", {"id1": int(rec1["dhash"], 16)}, 832, 1152)
    assert rec2["duplicate_of"] == "id1"
    assert any("Near-duplicate" in w for w in rec2["warnings"])


def test_apply_crop_and_dataset_zip_roundtrip(tmp_path: Path):
    src = tmp_path / "src.png"
    img = Image.new("RGB", (1600, 2000), (100, 150, 200))
    img.save(src)

    subset = tmp_path / "subset"
    out_file = subset / "001_test.png"
    res = apply_crop_and_save(src, out_file, 0.1, 0.1, 0.8, 0.8, 850, 1150, "png")
    assert res["width"] == 832
    assert res["height"] == 1152
    assert res["upscale_warning"] is False
    with Image.open(out_file) as saved:
        assert saved.size == (832, 1152)

    (subset / "001_test.txt").write_text("ohwx woman, photo, realistic, rating_safe, portrait", encoding="utf-8")
    project = {
        "name": "Demo",
        "trigger_word": "ohwx woman",
        "model_family": "pony",
        "training_goal": "person",
        "target_width": 832,
        "target_height": 1152,
        "images": [
            {
                "id": "abc",
                "cropped": True,
                "cropped_filename": "001_test.png",
                "target_width": 832,
                "target_height": 1152,
                "caption_sentence": "A portrait",
                "caption_tags": ["1girl", "solo"],
                "caption_raw": "ohwx woman, photo, realistic, rating_safe, portrait",
            }
        ],
    }

    zbytes = export_dataset_zip(project, subset)
    assert len(zbytes) > 100

    re_raw = tmp_path / "re_raw"
    re_sub = tmp_path / "re_sub"
    imported = import_dataset_zip(zbytes, re_raw, re_sub)
    assert imported["imported_count"] == 1
    assert imported["captions_count"] == 1
    assert imported["images"][0]["cropped"] is True
    assert "ohwx woman" in imported["images"][0]["caption_raw"]
