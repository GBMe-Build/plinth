"""CivitAI HTTP 451 (Unavailable For Legal Reasons) graceful handling."""

from __future__ import annotations

import re
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import civitai_browser as cb
from app.services.civitai_browser import (
    CIVITAI_LEGAL_BLOCK_CODE,
    CIVITAI_LEGAL_BLOCK_MESSAGE,
    CivitaiApiError,
    civitai_browser,
)
from app.services.downloader import DownloadManager
from app.services.model_manager import ModelManager
from app.state import session_secrets

ROOT = Path(__file__).resolve().parents[1]
LEGAL_HTML = "<!DOCTYPE html><html><head><title>Unavailable For Legal Reasons</title></head><body>blocked</body></html>"


@pytest.fixture()
def isolated_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    session_secrets.clear_civitai_key()
    civitai_browser._search_cache.clear()
    yield tmp_path
    session_secrets.clear_civitai_key()
    civitai_browser._search_cache.clear()


def _patch_client(monkeypatch: pytest.MonkeyPatch, handler) -> list[str]:
    """Route every httpx.Client created by the CivitAI browser through a MockTransport."""
    seen: list[str] = []

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return handler(request)

    real_client = httpx.Client

    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(recording)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(cb.httpx, "Client", factory)
    monkeypatch.setattr(cb.time, "sleep", lambda *_a, **_k: None)
    return seen


def _legal_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(451, headers={"content-type": "text/html"}, text=LEGAL_HTML)


def _assert_structured_451(resp) -> None:
    assert resp.status_code == 451
    body = resp.json()
    assert body["error_code"] == CIVITAI_LEGAL_BLOCK_CODE == "civitai_unavailable_legal"
    assert body["status_code"] == 451
    assert body["detail"] == CIVITAI_LEGAL_BLOCK_MESSAGE
    assert "HTTP 451" in body["detail"]
    assert "legal or regional" in body["detail"]
    assert "<" not in body["detail"] and "html" not in body["detail"].lower()
    assert "Traceback" not in resp.text


@pytest.mark.parametrize(
    "url,params",
    [
        ("/api/civitai/search", {"query": "portrait"}),
        ("/api/civitai/search", {"query": "https://civitai.com/models/99001"}),
        ("/api/civitai/search", {}),
        ("/api/civitai/lookup", {"q": "99001"}),
        ("/api/civitai/models/99001", {}),
        ("/api/civitai/versions/88001", {}),
    ],
)
def test_civitai_browse_detail_version_451_returns_structured_error(
    isolated_workspace: Path, monkeypatch: pytest.MonkeyPatch, url: str, params: dict
) -> None:
    seen = _patch_client(monkeypatch, _legal_handler)
    client = TestClient(app)
    resp = client.get(url, params=params)
    _assert_structured_451(resp)
    # No retries and no failover to the alternate CivitAI host on a legal block.
    assert len(seen) == 1


def test_civitai_451_does_not_send_or_leak_session_key(
    isolated_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_secrets.set_civitai_key("secret-key-451")
    _patch_client(monkeypatch, _legal_handler)
    resp = TestClient(app).get("/api/civitai/search", params={"query": "x"})
    _assert_structured_451(resp)
    assert "secret-key-451" not in resp.text


def test_civitai_non_451_errors_keep_existing_shape(
    isolated_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_client(monkeypatch, lambda req: httpx.Response(404, json={"error": "nope"}))
    resp = TestClient(app).get("/api/civitai/models/123")
    assert resp.status_code == 404
    assert isinstance(resp.json()["detail"], str)
    assert "error_code" not in resp.json()


def test_identify_451_returns_structured_error(isolated_workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import model_manager as mm

    def boom(*_a, **_k):
        raise CivitaiApiError(CIVITAI_LEGAL_BLOCK_MESSAGE, status_code=451, error_code=CIVITAI_LEGAL_BLOCK_CODE)

    monkeypatch.setattr(mm.model_manager, "identify_local_model", boom)
    resp = TestClient(app).post("/api/models/library/loras/whatever.safetensors/identify")
    _assert_structured_451(resp)


def _wait(mgr, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = mgr.get_download(job_id) if hasattr(mgr, "get_download") else mgr.get_job(job_id)
        if job and job.get("status") in ("completed", "error", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError("download did not finish")


def test_model_manager_download_451_plain_error_and_no_fallback_host(isolated_workspace: Path) -> None:
    hits: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        return httpx.Response(451, headers={"content-type": "text/html"}, text=LEGAL_HTML)

    mgr = ModelManager(
        disk_headroom_bytes=0,
        http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False),
    )
    started = mgr.start_download(version_id="451001", filename="blocked_451.safetensors", category="loras")
    job = _wait(mgr, started["job_id"])
    assert job["status"] == "error"
    assert job["error"] == CIVITAI_LEGAL_BLOCK_MESSAGE
    assert "<" not in job["error"]
    assert not job.get("needs_api_key")
    # Only the first CivitAI host is tried; the alternate host is not used to get around the block.
    assert len(set(hits)) == 1
    assert not (isolated_workspace / "plinth").exists() or not list((isolated_workspace).rglob("blocked_451.safetensors"))


def test_legacy_downloader_451_plain_error(isolated_workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hits: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.host)
        return httpx.Response(451, headers={"content-type": "text/html"}, text=LEGAL_HTML)

    real_client = httpx.Client
    import app.services.downloader as dl

    monkeypatch.setattr(
        dl.httpx, "Client", lambda *a, **k: real_client(*a, **{**k, "transport": httpx.MockTransport(handler)})
    )
    dm = DownloadManager()
    job = dm.start_civitai_download(version_id="451002", filename="legacy_451.safetensors")
    deadline = time.time() + 10
    while time.time() < deadline:
        cur = dm.get_job(job["job_id"])
        if cur and cur["status"] in ("completed", "error"):
            break
        time.sleep(0.05)
    cur = dm.get_job(job["job_id"])
    assert cur["status"] == "error"
    assert cur["error"] == CIVITAI_LEGAL_BLOCK_MESSAGE
    assert len(set(hits)) == 1


def test_legacy_downloader_strips_auth_on_cross_host_redirect(
    isolated_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_secrets.set_civitai_key("secret-redirect-key")
    seen: list[tuple[str, str]] = []
    payload = b"\x00safetensors-bytes" * 8

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.headers.get("authorization", "")))
        if request.url.host == "civitai.com":
            return httpx.Response(307, headers={"location": "https://cdn-lfs.example.com/file.safetensors"})
        return httpx.Response(
            200,
            headers={"content-type": "application/octet-stream", "content-length": str(len(payload))},
            content=payload,
        )

    real_client = httpx.Client
    import app.services.downloader as dl

    monkeypatch.setattr(
        dl.httpx, "Client", lambda *a, **k: real_client(*a, **{**k, "transport": httpx.MockTransport(handler)})
    )
    dm = DownloadManager()
    job = dm.start_civitai_download(version_id="451003", filename="redir_451.safetensors")
    deadline = time.time() + 10
    while time.time() < deadline:
        cur = dm.get_job(job["job_id"])
        if cur and cur["status"] in ("completed", "error"):
            break
        time.sleep(0.05)
    cur = dm.get_job(job["job_id"])
    assert cur["status"] == "completed", cur
    hosts = dict(seen)
    assert hosts.get("civitai.com") == "Bearer secret-redirect-key"
    assert "cdn-lfs.example.com" in hosts
    assert hosts["cdn-lfs.example.com"] == ""


def test_ui_has_civitai_legal_notice_and_hf_switch_button() -> None:
    html = (ROOT / "app/static/index.html").read_text(encoding="utf-8")
    js = (ROOT / "app/static/models.js").read_text(encoding="utf-8")
    css = (ROOT / "app/static/styles.css").read_text(encoding="utf-8")
    assert 'id="civitaiLegalNotice"' in html
    assert 'id="civitaiLegalSwitchHfBtn"' in html
    notice = html.split('id="civitaiLegalNotice"', 1)[1].split("</div>\n        </div>", 1)[0]
    assert "HTTP 451" in html.split('id="civitaiLegalNotice"', 1)[1][:1200]
    assert "Local upload and Installed Models still work normally." in html
    assert "Browse Hugging Face</button>" in html.split('id="civitaiLegalSwitchHfBtn"', 1)[1][:200]
    assert 'setModelsSubTab("huggingface")' in js
    assert "isCivitaiLegalBlockError" in js
    assert "civitai_unavailable_legal" in js
    assert ".civitai-legal-notice" in css
    ids = re.findall(r'\sid="([^"]+)"', html)
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    assert not dupes, dupes
    assert notice is not None
