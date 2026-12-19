"""Per-image crop save used by the cropper's Previous/Next navigation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from tests.conftest import make_sharp_image_bytes


def _setup_with_images(client: TestClient, count: int = 3) -> tuple[str, list[dict]]:
    r = client.post("/api/projects", json={"name": "nav_test", "trigger_word": "ohwx"})
    assert r.status_code == 200, r.text
    slug = r.json()["project"]["slug"] if "project" in r.json() else r.json()["slug"]
    files = [("files", (f"p{i}.png", make_sharp_image_bytes(1200 + i * 100, 1600), "image/png")) for i in range(count)]
    r = client.post(f"/api/projects/{slug}/images", files=files)
    assert r.status_code == 200, r.text
    return slug, r.json()["images"]


def _spec(img: dict, x: float) -> dict:
    return {"image_id": img["id"], "x": x, "y": 0.1, "w": 0.5, "h": 0.6, "target_width": 832, "target_height": 1152}


def test_single_crop_save_persists_only_that_image(client: TestClient, temp_workspace: Path) -> None:
    slug, images = _setup_with_images(client)
    other_before = images[1]["crop"]
    r = client.put(f"/api/projects/{slug}/images/{images[0]['id']}/crop", json=_spec(images[0], 0.2))
    assert r.status_code == 200, r.text
    assert r.json()["image"]["crop"]["x"] == 0.2

    saved = client.get(f"/api/projects/{slug}").json()["project"]["images"]
    assert saved[0]["crop"]["x"] == 0.2
    assert saved[1]["crop"] == other_before
    assert not saved[0].get("cropped")


def test_single_crop_save_regenerates_cropped_file_after_apply(client: TestClient, temp_workspace: Path) -> None:
    slug, images = _setup_with_images(client)
    crops = [{"image_id": i["id"], **i["crop"], "target_width": i["target_width"], "target_height": i["target_height"]} for i in images]
    assert client.post(f"/api/projects/{slug}/crop", json={"crops": crops}).status_code == 200
    proj = client.get(f"/api/projects/{slug}").json()["project"]
    cropped_dir = Path(proj["cropped_dir"])
    target = proj["images"][1]
    path = cropped_dir / target["cropped_filename"]
    before = path.read_bytes()
    others = {i["cropped_filename"]: (cropped_dir / i["cropped_filename"]).read_bytes() for i in proj["images"] if i["id"] != target["id"]}

    r = client.put(f"/api/projects/{slug}/images/{target['id']}/crop", json=_spec(target, 0.3))
    assert r.status_code == 200, r.text
    assert path.read_bytes() != before
    for name, data in others.items():
        assert (cropped_dir / name).read_bytes() == data


def test_single_crop_save_unknown_image_404(client: TestClient, temp_workspace: Path) -> None:
    slug, _ = _setup_with_images(client, 1)
    r = client.put(f"/api/projects/{slug}/images/missing/crop", json={"image_id": "missing", "x": 0, "y": 0, "w": 1, "h": 1, "target_width": 832, "target_height": 1152})
    assert r.status_code == 404
