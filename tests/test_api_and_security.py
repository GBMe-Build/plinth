"""End-to-end API integration tests and Civitai API key non-persistence security check."""

from __future__ import annotations

import io
import json
import logging
import time
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.state import project_store, session_secrets
from tests.conftest import make_sharp_image_bytes


SECRET_TEST_KEY = "SUPER_SECRET_CIVITAI_TEST_KEY_987654"


def _assert_secret_never_on_disk(root: Path, secret: str) -> None:
    for path in root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert secret.encode("utf-8") not in data, f"Secret leaked to disk in {path}!"


def test_full_end_to_end_workflow_and_security(client: TestClient, temp_workspace: Path, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    # 1. Health & frontend HTML/CSS/JS serve 200
    assert client.get("/").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    health = client.get("/api/health").json()
    assert health["ok"] is True
    assert health["has_civitai_key"] is False

    # 2. Store Civitai API key strictly in RAM
    r_key = client.post("/api/session/civitai-key", json={"api_key": SECRET_TEST_KEY})
    assert r_key.status_code == 200
    assert r_key.json()["has_key"] is True
    assert SECRET_TEST_KEY not in r_key.text

    # 3. Create project
    r_proj = client.post(
        "/api/projects",
        json={
            "name": "Elena Test",
            "trigger_word": "ohwx woman",
            "model_family": "pony",
            "training_goal": "person",
            "focus_note": "natural lighting",
            "vae_mode": "baked",
            "target_width": 832,
            "target_height": 1152,
        },
    )
    assert r_proj.status_code == 200
    slug = r_proj.json()["project"]["slug"]
    assert slug == "elena_test"

    # 4. Upload 2 images
    img1 = make_sharp_image_bytes(1200, 1600, (30, 100, 220))
    img2 = make_sharp_image_bytes(1600, 1200, (200, 80, 60))
    r_up = client.post(
        f"/api/projects/{slug}/images",
        files=[
            ("files", ("photo1.png", img1, "image/png")),
            ("files", ("photo2.png", img2, "image/png")),
        ],
    )
    assert r_up.status_code == 200
    images = r_up.json()["images"]
    assert len(images) == 2

    # 5. Crop with mixed orientations (photo1 portrait 832x1152, photo2 flipped landscape 1152x832)
    r_crop = client.post(
        f"/api/projects/{slug}/crop",
        json={
            "crops": [
                {
                    "image_id": images[0]["id"],
                    "x": 0.0,
                    "y": 0.0,
                    "w": 1.0,
                    "h": 1.0,
                    "target_width": 832,
                    "target_height": 1152,
                },
                {
                    "image_id": images[1]["id"],
                    "x": 0.0,
                    "y": 0.0,
                    "w": 1.0,
                    "h": 1.0,
                    "target_width": 1152,
                    "target_height": 832,
                },
            ],
            "output_format": "png",
        },
    )
    assert r_crop.status_code == 200
    crop_data = r_crop.json()
    assert crop_data["cropped_count"] == 2
    assert crop_data["mixed_orientations"] is True
    assert crop_data["enable_bucket"] is True

    # 6. Run isolated JoyCaption subprocess in mock mode
    r_cap = client.post(
        f"/api/projects/{slug}/captions/generate",
        json={"use_pony_score_tags": False, "strip_goal_tags": True, "mock_mode": True},
    )
    assert r_cap.status_code == 200

    deadline = time.time() + 10
    status = {}
    while time.time() < deadline:
        status = client.get(f"/api/projects/{slug}/captions/status").json()
        if status["status"] in ("completed", "error"):
            break
        time.sleep(0.1)
    assert status["status"] == "completed"
    assert status["processed"] == 2

    # Verify person identity tags were stripped and Pony score tags are off
    proj_after = client.get(f"/api/projects/{slug}").json()["project"]
    for im in proj_after["images"]:
        assert "ohwx woman, photo, realistic, rating_safe" in im["caption_raw"]
        assert "score_9" not in im["caption_raw"]
        assert "brown hair" not in im["caption_tags"]

    # 7. Bulk edit captions
    r_bulk = client.post(
        f"/api/projects/{slug}/captions/bulk",
        json={"action": "append_tag", "value": "sharp focus"},
    )
    assert r_bulk.status_code == 200
    assert all("sharp focus" in im["caption_raw"] for im in r_bulk.json()["images"])

    # 8. Export Dataset ZIP and re-import into a second project
    r_zip = client.get(f"/api/projects/{slug}/dataset.zip")
    assert r_zip.status_code == 200
    assert len(r_zip.content) > 200

    r_proj2 = client.post("/api/projects", json={"name": "Elena Retrain", "trigger_word": "ohwx woman"})
    slug2 = r_proj2.json()["project"]["slug"]
    r_imp = client.post(
        f"/api/projects/{slug2}/import-zip",
        files={"file": ("dataset.zip", r_zip.content, "application/zip")},
    )
    assert r_imp.status_code == 200
    assert r_imp.json()["imported_count"] == 2
    assert r_imp.json()["captions_count"] == 2

    # 9. Native dry-run training start -> writes native_train_config.json and sample_prompts.txt
    r_train = client.post(
        f"/api/projects/{slug}/training/start",
        json={"dry_run": True},
    )
    assert r_train.status_code == 200
    train_data = r_train.json()
    assert train_data["engine"] == "native"
    assert train_data["status"]["status"] == "dry_run"
    cfg_files = train_data["config_files"]
    assert Path(cfg_files["sample_prompts"]).exists()
    native_cfg = project_store.ensure_project_dirs(slug)["config"] / "native_train_config.json"
    assert native_cfg.is_file()
    native_data = json.loads(native_cfg.read_text(encoding="utf-8"))
    assert native_data["enable_bucket"] is True
    assert Path(native_data["subset_dir"]).is_dir()
    assert str(native_cfg) in train_data["status"]["command"]

    # 10. SECURITY CHECK: Verify Civitai API key NEVER touched disk anywhere
    _assert_secret_never_on_disk(temp_workspace, SECRET_TEST_KEY)
    with zipfile.ZipFile(io.BytesIO(r_zip.content)) as archive:
        for name in archive.namelist():
            assert SECRET_TEST_KEY not in name
            assert SECRET_TEST_KEY.encode() not in archive.read(name), f"Secret leaked in exported ZIP: {name}"
    responses = [
        r_key, r_proj, r_up, r_crop, r_cap, r_bulk, r_proj2, r_imp, r_train,
        client.get(f"/api/projects/{slug}"),
        client.get(f"/api/projects/{slug}/training/status"),
        client.get("/api/training/active"),
        client.get("/api/session/civitai-key/status"),
        client.get("/api/health"),
    ]
    for response in responses:
        assert SECRET_TEST_KEY not in response.text
    assert SECRET_TEST_KEY not in caplog.text
    captured = capfd.readouterr()
    assert SECRET_TEST_KEY not in captured.out
    assert SECRET_TEST_KEY not in captured.err

    # Clear key from RAM and confirm
    r_del = client.delete("/api/session/civitai-key")
    assert r_del.status_code == 200
    assert client.get("/api/session/civitai-key/status").json()["has_key"] is False
    assert session_secrets.get_civitai_key() is None
    _assert_secret_never_on_disk(temp_workspace, SECRET_TEST_KEY)
