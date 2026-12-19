"""Phase 2 tests — CivitAI Browser, Hardened Resumable Downloader, and Local Model Manager."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.civitai_browser import (
    civitai_browser,
    infer_destination_folder,
    parse_civitai_lookup,
)
from app.services.model_manager import (
    ModelManager,
    parse_content_disposition_filename,
    sanitize_model_filename,
    validate_safetensors_file,
)
from app.state import session_secrets


def _make_valid_safetensors_bytes(payload_seed: bytes = b"\x00\x01\x02\x03") -> bytes:
    """Build a tiny, strictly valid .safetensors binary."""
    tensor_bytes = payload_seed * 8  # 32 bytes = 8 float32 values
    header = {
        "__metadata__": {"modelspec.title": "test_model"},
        "weight": {"dtype": "F32", "shape": [8], "data_offsets": [0, len(tensor_bytes)]},
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + tensor_bytes


@pytest.fixture()
def isolated_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    session_secrets.clear_civitai_key()
    return tmp_path


# ----------------------------------------------------------------------
# 1. URL / ID PARSING & DESTINATION FOLDER ROUTING
# ----------------------------------------------------------------------


def test_parse_civitai_lookup_variants() -> None:
    assert parse_civitai_lookup("123456") == {"kind": "model", "id": "123456"}
    assert parse_civitai_lookup("https://civitai.com/models/4201/realistic-vision") == {
        "kind": "model",
        "id": "4201",
    }
    assert parse_civitai_lookup("https://civitai.com/models/4201?modelVersionId=9988") == {
        "kind": "model",
        "id": "4201",
        "version_id": "9988",
    }
    assert parse_civitai_lookup("https://civitai.red/api/download/models/3522815") == {
        "kind": "version",
        "id": "3522815",
    }
    assert parse_civitai_lookup("v:77777") == {"kind": "version", "id": "77777"}
    assert parse_civitai_lookup("anime portrait lora") is None


def test_infer_destination_folder_routing() -> None:
    assert infer_destination_folder("Checkpoint", "realtastic.safetensors") == "checkpoints"
    assert infer_destination_folder("LORA", "character_v1.safetensors") == "loras"
    assert infer_destination_folder("DoRA", "style.safetensors") == "loras"
    assert infer_destination_folder("VAE", "sdxl_vae.safetensors") == "vae"
    assert infer_destination_folder("TextualInversion", "neg_embed.pt") == "embeddings"
    assert infer_destination_folder("Other", "clip_l.safetensors", "CLIP-L") == "text_encoder"
    assert infer_destination_folder("VAE", "open_clip_g_te2.safetensors", "CLIP-G Text Encoder") == "text_encoder"


# ----------------------------------------------------------------------
# 2. CIVITAI SEARCH & DETAIL PROXY (MOCKED HTTP)
# ----------------------------------------------------------------------


def test_civitai_search_and_detail_proxy(isolated_workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample_model = {
        "id": 99001,
        "name": "Plinth Test LoRA",
        "type": "LORA",
        "nsfw": False,
        "description": "<p>Great <b>portrait</b> LoRA.</p>",
        "creator": {"username": "tester"},
        "stats": {"downloadCount": 1234, "rating": 4.9, "ratingCount": 55},
        "tags": ["portrait"],
        "modelVersions": [
            {
                "id": 88001,
                "modelId": 99001,
                "name": "v1.0",
                "baseModel": "Pony",
                "trainedWords": ["plinth_hero", "studio light"],
                "description": "<p>Use weight 0.8</p>",
                "files": [
                    {
                        "id": 77001,
                        "name": "plinth_test_lora.safetensors",
                        "sizeKB": 102400,
                        "primary": True,
                        "type": "Model",
                        "metadata": {"format": "SafeTensor", "fp": "fp16"},
                        "hashes": {"SHA256": "ABCDEF123456"},
                        "downloadUrl": "https://civitai.com/api/download/models/88001",
                    }
                ],
                "images": [{"url": "https://image.civitai.com/sample.jpg", "nsfw": False, "width": 512, "height": 512}],
            }
        ],
    }

    def fake_request_json(path: str, params=None, timeout=20.0):
        if path == "/api/v1/models":
            return {"items": [sample_model], "metadata": {"nextCursor": "cur_2", "totalItems": 1}}
        if path == "/api/v1/models/99001":
            return sample_model
        raise AssertionError(f"Unexpected path: {path}")

    monkeypatch.setattr(civitai_browser, "_request_json", fake_request_json)
    civitai_browser._search_cache.clear()

    client = TestClient(app)
    r = client.get("/api/civitai/search", params={"query": "portrait", "types": "LORA"})
    assert r.status_code == 200
    body = r.json()
    assert len(body["items"]) == 1
    assert body["items"][0]["name"] == "Plinth Test LoRA"
    assert body["items"][0]["default_folder"] == "loras"
    assert body["items"][0]["description"] == "Great portrait LoRA."
    assert body["metadata"]["next_cursor"] == "cur_2"

    # Direct URL lookup via search box
    r_url = client.get("/api/civitai/search", params={"query": "https://civitai.com/models/99001"})
    assert r_url.status_code == 200
    assert r_url.json()["lookup_match"] is True
    assert r_url.json()["items"][0]["id"] == 99001

    # Detail endpoint
    r_det = client.get("/api/civitai/models/99001")
    assert r_det.status_code == 200
    assert r_det.json()["versions"][0]["trained_words"] == ["plinth_hero", "studio light"]


# ----------------------------------------------------------------------
# 3. FILENAME SANITIZATION & CONTENT-DISPOSITION
# ----------------------------------------------------------------------


def test_filename_sanitization_and_content_disposition() -> None:
    assert parse_content_disposition_filename('attachment; filename="my_model.safetensors"') == "my_model.safetensors"
    assert (
        parse_content_disposition_filename("attachment; filename*=UTF-8''RealTastic%20Pro%20V2.safetensors")
        == "RealTastic Pro V2.safetensors"
    )
    assert sanitize_model_filename("../../../etc/passwd.safetensors") == "passwd.safetensors"
    assert sanitize_model_filename("..\\..\\evil\\name.safetensors") == "name.safetensors"
    assert sanitize_model_filename("  weird name (v2)!.safetensors ") == "weird_name_v2.safetensors"
    assert sanitize_model_filename("no_extension_name") == "no_extension_name.safetensors"

    with pytest.raises(ValueError):
        sanitize_model_filename("legacy_pickle.ckpt")
    with pytest.raises(ValueError):
        sanitize_model_filename("login_page.html")
    with pytest.raises(ValueError):
        sanitize_model_filename("archive.zip")


# ----------------------------------------------------------------------
# 4. PUBLIC DOWNLOAD WITHOUT API KEY + CROSS-HOST REDIRECT AUTH STRIPPING
# ----------------------------------------------------------------------


def test_public_download_without_api_key_and_sidecar_and_preview(isolated_workspace: Path) -> None:
    st_bytes = _make_valid_safetensors_bytes(b"ABCD")
    expected_sha = hashlib.sha256(st_bytes).hexdigest()
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        return httpx.Response(
            200,
            headers={
                "content-type": "application/octet-stream",
                "content-length": str(len(st_bytes)),
                "content-disposition": 'attachment; filename="public_lora.safetensors"',
            },
            content=st_bytes,
        )

    transport = httpx.MockTransport(handler)
    mgr = ModelManager(
        disk_headroom_bytes=0,
        http_client_factory=lambda: httpx.Client(transport=transport, follow_redirects=False),
    )

    # Ensure NO API key is set
    assert not session_secrets.has_civitai_key()

    # Mock preview thumbnail fetch so no live internet call occurs
    fake_jpg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
    with patch("app.services.model_manager.fetch_and_cache_thumbnail") as mock_thumb:
        def fake_save(url, dest_path=None):
            p = dest_path.with_suffix(".jpg")
            p.write_bytes(fake_jpg)
            return p

        mock_thumb.side_effect = fake_save

        job = mgr.start_download(
            version_id="55501",
            download_url="https://civitai.com/api/download/models/55501",
            category="loras",
            expected_sha256=expected_sha,
            model_name="Public Portrait LoRA",
            version_name="v1",
            civitai_model_id=12345,
            base_model="Pony",
            trigger_words=["hero_trigger", "cinematic"],
            recommended_weight=0.75,
            preview_url="https://image.civitai.com/preview.jpg",
            run_sync=True,
        )

    assert job["status"] == "completed", job.get("error")
    assert job["sha256"] == expected_sha
    assert "authorization" not in {k.lower() for k in seen_headers[0]}

    final_path = Path(job["final_path"])
    assert final_path.exists()
    assert final_path.name == "public_lora.safetensors"
    assert final_path.parent.name == "loras"
    assert not Path(job["part_path"]).exists()

    # Verify sidecar metadata and preview file
    sidecar = json.loads(Path(f"{final_path}.plinth.json").read_text(encoding="utf-8"))
    assert sidecar["trigger_words"] == ["hero_trigger", "cinematic"]
    assert sidecar["recommended_weight"] == 0.75
    assert sidecar["sha256"] == expected_sha
    assert Path(f"{final_path}.preview.jpg").exists()


def test_cross_host_redirect_strips_authorization_header(isolated_workspace: Path) -> None:
    st_bytes = _make_valid_safetensors_bytes(b"REDR")
    session_secrets.set_civitai_key("super-secret-civitai-token-123")
    recorded: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append((request.url.host, request.headers.get("authorization")))
        if request.url.host == "civitai.com":
            return httpx.Response(
                302,
                headers={"location": "https://cdn.r2.cloudflarestorage.com/presigned/model.safetensors"},
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/octet-stream", "content-length": str(len(st_bytes))},
            content=st_bytes,
        )

    transport = httpx.MockTransport(handler)
    mgr = ModelManager(
        disk_headroom_bytes=0,
        http_client_factory=lambda: httpx.Client(transport=transport, follow_redirects=False),
    )
    job = mgr.start_download(
        download_url="https://civitai.com/api/download/models/99999",
        filename="redirect_test.safetensors",
        category="checkpoints",
        run_sync=True,
    )
    assert job["status"] == "completed", job.get("error")
    assert len(recorded) == 2
    assert recorded[0] == ("civitai.com", "Bearer super-secret-civitai-token-123")
    # CRITICAL: Authorization MUST be stripped on cross-host redirect!
    assert recorded[1] == ("cdn.r2.cloudflarestorage.com", None)


# ----------------------------------------------------------------------
# 5. GATED 401/403 & HTML LOGIN-WALL REJECTION
# ----------------------------------------------------------------------


def test_gated_401_and_html_login_wall_never_saved(isolated_workspace: Path) -> None:
    # Case A: HTTP 401 without API key
    def handler_401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Unauthorized")

    mgr_401 = ModelManager(
        disk_headroom_bytes=0,
        http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler_401), follow_redirects=False),
    )
    job_401 = mgr_401.start_download(
        download_url="https://civitai.com/api/download/models/40101",
        filename="gated_model.safetensors",
        category="checkpoints",
        run_sync=True,
    )
    assert job_401["status"] == "error"
    assert job_401["needs_api_key"] is True
    assert "api key" in (job_401["error"] or "").lower()
    assert not Path(job_401["final_path"]).exists()

    # Case B: HTTP 200 returning text/html login page
    def handler_html_ct(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text="<html>Login</html>")

    mgr_html = ModelManager(
        disk_headroom_bytes=0,
        http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler_html_ct), follow_redirects=False),
    )
    job_html = mgr_html.start_download(
        download_url="https://civitai.com/api/download/models/40102",
        filename="login_wall.safetensors",
        category="checkpoints",
        run_sync=True,
    )
    assert job_html["status"] == "error"
    assert not Path(job_html["final_path"]).exists()
    assert not Path(job_html["part_path"]).exists()

    # Case C: HTTP 200 masquerading as application/octet-stream with <!DOCTYPE html> body
    def handler_html_magic(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/octet-stream"},
            content=b"<!DOCTYPE html><html><body>Please sign in</body></html>",
        )

    mgr_magic = ModelManager(
        disk_headroom_bytes=0,
        http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler_html_magic), follow_redirects=False),
    )
    job_magic = mgr_magic.start_download(
        download_url="https://civitai.com/api/download/models/40103",
        filename="disguised_html.safetensors",
        category="checkpoints",
        run_sync=True,
    )
    assert job_magic["status"] == "error"
    assert not Path(job_magic["final_path"]).exists()
    assert not Path(job_magic["part_path"]).exists()


# ----------------------------------------------------------------------
# 6. DISK-SPACE CHECK, RANGE RESUME, AND SHA256 MISMATCH CLEANUP
# ----------------------------------------------------------------------


def test_disk_space_check_rejects_oversized_download(isolated_workspace: Path) -> None:
    mgr = ModelManager(disk_headroom_bytes=1024 * 1024)
    fake_usage = SimpleNamespace(total=10_000_000, used=9_500_000, free=500_000)
    with patch("app.services.model_manager.shutil.disk_usage", return_value=fake_usage):
        with pytest.raises(ValueError, match="Insufficient disk space"):
            mgr.start_download(
                download_url="https://civitai.com/api/download/models/999",
                filename="huge_model.safetensors",
                category="checkpoints",
                expected_size_bytes=5_000_000_000,
            )


def test_resumable_range_download_and_text_encoder_routing(isolated_workspace: Path) -> None:
    st_bytes = _make_valid_safetensors_bytes(b"RESM")
    split_at = len(st_bytes) // 2
    expected_sha = hashlib.sha256(st_bytes).hexdigest()

    # Pre-seed hidden .part file with the first half of the file
    te_dir = isolated_workspace / "models" / "text_encoder"
    te_dir.mkdir(parents=True, exist_ok=True)
    part_file = te_dir / ".clip_l_resume.safetensors.part"
    part_file.write_bytes(st_bytes[:split_at])

    seen_range: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range")
        seen_range.append(rng)
        assert rng == f"bytes={split_at}-"
        tail = st_bytes[split_at:]
        return httpx.Response(
            206,
            headers={
                "content-type": "application/octet-stream",
                "content-length": str(len(tail)),
                "content-range": f"bytes {split_at}-{len(st_bytes) - 1}/{len(st_bytes)}",
            },
            content=tail,
        )

    mgr = ModelManager(
        disk_headroom_bytes=0,
        http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False),
    )
    job = mgr.start_download(
        download_url="https://civitai.com/api/download/models/77777",
        filename="clip_l_resume.safetensors",
        category="text_encoder",
        expected_sha256=expected_sha,
        run_sync=True,
    )
    assert job["status"] == "completed", job.get("error")
    assert seen_range == [f"bytes={split_at}-"]
    final_path = Path(job["final_path"])
    assert final_path.parent == te_dir
    assert final_path.read_bytes() == st_bytes
    assert not part_file.exists()


def test_sha256_mismatch_deletes_part_and_fails_cleanly(isolated_workspace: Path) -> None:
    st_bytes = _make_valid_safetensors_bytes(b"HASH")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/octet-stream", "content-length": str(len(st_bytes))},
            content=st_bytes,
        )

    mgr = ModelManager(
        disk_headroom_bytes=0,
        http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False),
    )
    job = mgr.start_download(
        download_url="https://civitai.com/api/download/models/88888",
        filename="bad_hash.safetensors",
        category="checkpoints",
        expected_sha256="0" * 64,
        run_sync=True,
    )
    assert job["status"] == "error"
    assert "sha256" in (job["error"] or "").lower()
    assert not Path(job["final_path"]).exists()
    assert not Path(job["part_path"]).exists()


# ----------------------------------------------------------------------
# 7. LOCAL MODEL MANAGER, SAFE DELETE, AND GENERATE TRIGGER SURFACING
# ----------------------------------------------------------------------


def test_local_library_metadata_delete_and_forge_lora_triggers(isolated_workspace: Path) -> None:
    loras_dir = isolated_workspace / "models" / "loras"
    loras_dir.mkdir(parents=True, exist_ok=True)
    lora_file = loras_dir / "cyber_portrait.safetensors"
    lora_file.write_bytes(_make_valid_safetensors_bytes(b"LORA"))

    te_dir = isolated_workspace / "models" / "text_encoder"
    te_dir.mkdir(parents=True, exist_ok=True)
    (te_dir / "clip_l.safetensors").write_bytes(_make_valid_safetensors_bytes(b"CLIPL"))

    client = TestClient(app)

    # List library
    r_list = client.get("/api/models/library")
    assert r_list.status_code == 200
    data = r_list.json()
    assert data["total"] == 2
    assert data["counts"]["loras"] == 1
    assert data["counts"]["text_encoder"] == 1

    # Update metadata (trigger words & recommended weight)
    r_meta = client.put(
        "/api/models/library/loras/cyber_portrait.safetensors/metadata",
        json={
            "model_name": "Cyber Portrait",
            "trigger_words": ["cyber_style", "neon glow"],
            "recommended_weight": 0.85,
            "notes": "Works great on Pony",
            "base_model": "Pony",
        },
    )
    assert r_meta.status_code == 200
    assert r_meta.json()["metadata"]["trigger_words"] == ["cyber_style", "neon glow"]

    # Verify /api/forge/loras surfaces saved trigger_words & recommended_weight even when Forge is offline
    with patch("app.main.forge_request", side_effect=Exception("offline")):
        # Use ForgeOfflineError so endpoint catches it cleanly
        from app.services.forge_proxy import ForgeOfflineError

        with patch("app.main.forge_request", side_effect=ForgeOfflineError("offline")):
            r_loras = client.get("/api/forge/loras", params={"refresh": "false"})
            assert r_loras.status_code == 200
            loras = r_loras.json()["loras"]
            match = [l for l in loras if l["name"] == "cyber_portrait"]
            assert len(match) == 1
            assert match[0]["trigger_words"] == ["cyber_style", "neon glow"]
            assert match[0]["recommended_weight"] == 0.85

    # Path traversal delete must be rejected