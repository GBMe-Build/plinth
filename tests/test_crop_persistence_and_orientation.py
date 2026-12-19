"""Regression tests: thumbnail-switch crop persistence, Apply Crops, and orientation auto-crop."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.services.imaging import orientation_target


def _png(w: int, h: int, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    color = (40, 120, 210, 160) if mode == "RGBA" else (40, 120, 210)
    Image.new(mode, (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg(w: int, h: int, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (w, h), (200, 80, 40, 0) if mode == "CMYK" else (200, 80, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def _project(client: TestClient, name: str) -> str:
    r = client.post("/api/projects", json={"name": name, "trigger_word": "ohwx", "target_width": 832, "target_height": 1152})
    assert r.status_code == 200, r.text
    return r.json()["project"]["slug"]


def _upload(client: TestClient, slug: str, files: list[tuple[str, bytes, str]]) -> list[dict]:
    r = client.post(f"/api/projects/{slug}/images", files=[("files", f) for f in files])
    assert r.status_code == 200, r.text
    return r.json()["images"]


def test_orientation_target_rules() -> None:
    assert orientation_target(1600, 1200, 832, 1152) == (1152, 832)  # landscape photo
    assert orientation_target(1200, 1600, 832, 1152) == (832, 1152)  # portrait photo
    assert orientation_target(1200, 1600, 1152, 832) == (832, 1152)  # project default landscape
    assert orientation_target(1600, 1200, 1152, 832) == (1152, 832)
    assert orientation_target(1000, 1000, 832, 1152) == (832, 1152)  # square photo keeps default
    assert orientation_target(1600, 1200, 1024, 1024) == (1024, 1024)  # square project


def test_upload_assigns_orientation_matching_centered_crop(client: TestClient, temp_workspace: Path) -> None:
    slug = _project(client, "orient")
    imgs = _upload(client, slug, [
        ("land.jpg", _jpeg(1600, 1200), "image/jpeg"),
        ("port.png", _png(1200, 1600, "RGBA"), "image/png"),
        ("square.png", _png(1400, 1400), "image/png"),
    ])
    land, port, square = imgs
    assert (land["target_width"], land["target_height"]) == (1152, 832)
    assert (port["target_width"], port["target_height"]) == (832, 1152)
    assert (square["target_width"], square["target_height"]) == (832, 1152)
    # Auto-crop boxes are centered (horizontally and vertically)
    for img in imgs:
        c = img["crop"]
        assert abs(c["x"] - (1 - c["w"]) / 2) < 1e-5
        assert abs(c["y"] - (1 - c["h"]) / 2) < 1e-5
        # box matches the photo's target aspect ratio
        ratio = (c["w"] * img["width"]) / (c["h"] * img["height"])
        assert abs(ratio - img["target_width"] / img["target_height"]) < 0.01


def test_exif_rotated_photo_uses_displayed_orientation(client: TestClient, temp_workspace: Path) -> None:
    buf = io.BytesIO()
    im = Image.new("RGB", (1600, 1200), (10, 200, 90))
    exif = im.getexif()
    exif[274] = 6  # rotate 90 CW on display -> portrait
    im.save(buf, format="JPEG", exif=exif)
    slug = _project(client, "exif")
    img = _upload(client, slug, [("rot.jpg", buf.getvalue(), "image/jpeg")])[0]
    assert (img["width"], img["height"]) == (1200, 1600)
    assert (img["target_width"], img["target_height"]) == (832, 1152)


def test_single_crop_save_persists_across_reload_and_clamps_overshoot(client: TestClient, temp_workspace: Path) -> None:
    slug = _project(client, "persist")
    imgs = _upload(client, slug, [
        ("a.jpg", _jpeg(1200, 1600), "image/jpeg"),
        ("b.png", _png(1600, 1200, "RGBA"), "image/png"),
    ])
    a = imgs[0]
    saved = {"image_id": a["id"], "x": 0.21, "y": 0.33, "w": 0.53, "h": 0.55, "target_width": 832, "target_height": 1152}
    r = client.put(f"/api/projects/{slug}/images/{a['id']}/crop", json=saved)
    assert r.status_code == 200, r.text
    # Simulate thumbnail click on photo 2: save photo 2 too, photo 1 must stay
    b = imgs[1]
    r = client.put(f"/api/projects/{slug}/images/{b['id']}/crop", json={
        "image_id": b["id"], "x": -0.0000001, "y": 0.0, "w": 1.0000001, "h": 1.0,
        "target_width": 1152, "target_height": 832,
    })
    assert r.status_code == 200, r.text
    reloaded = client.get(f"/api/projects/{slug}").json()["project"]["images"]
    assert reloaded[0]["crop"] == {"x": 0.21, "y": 0.33, "w": 0.53, "h": 0.55}
    assert reloaded[1]["crop"]["x"] == 0.0 and reloaded[1]["crop"]["w"] == 1.0
    assert (reloaded[1]["target_width"], reloaded[1]["target_height"]) == (1152, 832)


def test_apply_crops_rgba_png_jpeg_cmyk_and_flipped(client: TestClient, temp_workspace: Path) -> None:
    slug = _project(client, "apply")
    imgs = _upload(client, slug, [
        ("port.jpg", _jpeg(1200, 1600), "image/jpeg"),
        ("rgba.png", _png(1600, 1200, "RGBA"), "image/png"),
        ("palette.png", _png(1500, 1500, "P"), "image/png"),
        ("cmyk.jpg", _jpeg(1300, 900, "CMYK"), "image/jpeg"),
    ])
    crops = []
    for i, img in enumerate(imgs):
        tw, th = img["target_width"], img["target_height"]
        if i == 0:  # user manually flipped the portrait photo to landscape
            tw, th = th, tw
        crops.append({"image_id": img["id"], **img["crop"], "target_width": tw, "target_height": th})
    # tiny float overshoot must not 422
    crops[1]["x"] = -1e-7
    r = client.post(f"/api/projects/{slug}/crop", json={"crops": crops, "output_format": "png"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["cropped_count"] == 4
    assert body["mixed_orientations"] is True
    assert body["enable_bucket"] is True
    out = {i["id"]: i for i in body["images"]}
    for spec in crops:
        img = out[spec["image_id"]]
        path = Path(body["cropped_dir"]) / img["cropped_filename"]
        assert path.is_file()
        with Image.open(path) as im:
            assert im.size == (img["target_width"], img["target_height"])
            assert im.mode == "RGB"
    assert (out[crops[0]["image_id"]]["target_width"], out[crops[0]["image_id"]]["target_height"]) == (1152, 832)


def test_frontend_thumbnail_click_saves_asynchronously_while_switching_instantly(client: TestClient) -> None:
    js = client.get("/static/app.js").text
    assert "tile.onclick = () => selectCropperImage(img.id);" in js
    body = js.split("function selectCropperImage(", 1)[1].split("\n}\n", 1)[0]
    assert "queueCropSave(current);" in body
    assert "await " not in body
    assert "state.selectedImageId = id;" in body
    assert "ensureImageCrop(img);" in js.split("function renderCropper(", 1)[1]
    assert "await flushPendingCropSaves();" in js.split("async function applyAllCrops(", 1)[1]
    html = client.get("/").text
    assert 'id="cropErrorBanner"' in html
    assert 'id="applyCropsProgressWrap"' in html
