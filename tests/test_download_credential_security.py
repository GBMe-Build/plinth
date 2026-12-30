"""Regression tests for download credential isolation and persistence."""

import io
import json
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest

from app.services import downloader as dl
from app.services import model_manager as mm
from app.state import session_secrets
from tests.test_models_phase2 import (
    _make_large_safetensors_bytes,
    _make_valid_safetensors_bytes,
    _range_server,
)

CIVITAI = "civitai-secret-regression-123"
HF = "hf-secret-regression-456"
CDN = "https://cdn.r2.cloudflarestorage.com/model.safetensors?X-Amz-Signature=abc%2Fdef&X-Amz-Security-Token=signed%3D"


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("STUDIO_WORKSPACE_ROOT", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    session_secrets.clear_civitai_key()
    session_secrets.clear_hf_token()
    session_secrets.set_civitai_key(CIVITAI)
    session_secrets.set_hf_token(HF)
    yield tmp_path
    session_secrets.clear_civitai_key()
    session_secrets.clear_hf_token()


def _response(payload: bytes | None = None) -> httpx.Response:
    data = payload if payload is not None else _make_valid_safetensors_bytes()
    return httpx.Response(200, headers={"content-type": "application/octet-stream"}, content=data)


def _manager(handler):
    return mm.ModelManager(
        disk_headroom_bytes=0,
        http_client_factory=lambda: httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False),
    )


def _assert_clean(root: Path, *secrets: str):
    for path in root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            for secret in secrets:
                assert secret.encode() not in data, f"{secret} persisted in {path}"


@pytest.mark.parametrize(
    "start,owner,key",
    [
        (f"https://civitai.com/api/download/models/1?type=Model&token={CIVITAI}", "civitai.com", CIVITAI),
        (f"https://huggingface.co/owner/repo/resolve/main/model.safetensors?api_key={HF}", "huggingface.co", HF),
    ],
)
def test_query_credentials_become_host_scoped_headers(workspace, start, owner, key, caplog):
    # The URL alone must authenticate the download, without persisting its credential.
    session_secrets.clear_civitai_key()
    session_secrets.clear_hf_token()
    seen = []

    def handler(req):
        seen.append(req)
        if req.url.host == owner:
            return httpx.Response(302, headers={"location": CDN + f"&token={key}&access_token={key}"})
        return _response()

    job = _manager(handler).start_download(download_url=start, filename="model.safetensors", run_sync=True)
    assert job["status"] == "completed", job.get("error")
    assert seen[0].headers.get("authorization") == f"Bearer {key}"
    assert len(seen) == 2
    assert seen[1].headers.get("authorization") is None
    assert str(seen[1].url) == CDN
    assert key not in str(seen[0].url)
    assert key not in json.dumps(job)
    assert key not in caplog.text
    _assert_clean(workspace, CIVITAI, HF)


@pytest.mark.parametrize(
    "target",
    [
        CDN,
        "https://bucket.s3.amazonaws.com/model.safetensors?X-Amz-Signature=abc",
        "http://civitai.com/api/download/models/1",
        "http://huggingface.co/owner/repo/resolve/main/model.safetensors",
        "https://civitai.com:8443/model.safetensors",
        "https://huggingface.co:8443/model.safetensors",
        "https://civitai.com.evil.example/model.safetensors",
    ],
)
@pytest.mark.parametrize("start", [
    "https://civitai.com/api/download/models/1",
    "https://huggingface.co/owner/repo/resolve/main/model.safetensors",
])
def test_redirects_never_send_credentials_to_untrusted_targets(workspace, start, target):
    seen = []

    def handler(req):
        seen.append(req)
        if len(seen) == 1:
            sep = "&" if "?" in target else "?"
            return httpx.Response(302, headers={"location": target + f"{sep}token={CIVITAI}&%61pi_key={HF}"})
        return _response()

    job = _manager(handler).start_download(download_url=start, filename="model.safetensors", run_sync=True)
    assert job["status"] == "completed", job.get("error")
    expected = CIVITAI if "civitai.com" in httpx.URL(start).host else HF
    assert seen[0].headers.get("authorization") == f"Bearer {expected}"
    assert len(seen) == 2
    assert seen[1].headers.get("authorization") is None
    assert CIVITAI not in str(seen[1].url) and HF not in str(seen[1].url)


def test_cross_provider_redirect_uses_only_the_destination_providers_key(workspace):
    seen = []

    def handler(req):
        seen.append((req.url.host, req.headers.get("authorization")))
        if len(seen) == 1:
            return httpx.Response(302, headers={"location": "https://huggingface.co/owner/repo/resolve/main/a.safetensors"})
        if len(seen) == 2:
            return httpx.Response(302, headers={"location": CDN})
        return _response()

    job = _manager(handler).start_download(version_id="1", filename="model.safetensors", run_sync=True)
    assert job["status"] == "completed", job.get("error")
    assert seen == [
        ("civitai.com", f"Bearer {CIVITAI}"),
        ("huggingface.co", f"Bearer {HF}"),
        ("cdn.r2.cloudflarestorage.com", None),
    ]


def test_direct_authenticated_civitai_file_uses_builtin_downloader(workspace, monkeypatch):
    session_secrets.clear_civitai_key()
    payload = _make_large_safetensors_bytes(9 * 1024 * 1024)
    seen = []
    server = _range_server(payload, [])
    main_requests = {"n": 0}

    def handler(req):
        seen.append(req)
        if req.url.host == "cdn.r2.cloudflarestorage.com":
            return server(req)
        # The initial request is served directly; later parallel requests redirect.
        if req.headers.get("range") not in (None, "bytes=0-63"):
            return httpx.Response(302, headers={"location": CDN + f"&token={CIVITAI}"})
        main_requests["n"] += 1
        return server(req)

    def forbidden(*args, **kwargs):
        raise AssertionError("aria2c must not run an authenticated CivitAI download")

    monkeypatch.setattr(mm.ModelManager, "_aria2_available", lambda self: "/usr/bin/aria2c")
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    job = _manager(handler).start_download(
        download_url=f"https://civitai.com/api/download/models/1?token={CIVITAI}",
        filename="big.safetensors",
        category="checkpoints",
        run_sync=True,
    )
    assert job["status"] == "completed", job.get("error")
    assert Path(job["final_path"]).read_bytes() == payload
    official = [r for r in seen if r.url.host == "civitai.com"]
    cdn = [r for r in seen if r.url.host != "civitai.com"]
    assert official and all(r.headers.get("authorization") == f"Bearer {CIVITAI}" for r in official)
    assert cdn and all(r.headers.get("authorization") is None for r in cdn)
    assert all(CIVITAI not in str(r.url) for r in seen)
    assert mm._job_credentials.get() is None
    _assert_clean(workspace, CIVITAI, HF)


def test_aria2_cdn_execution_and_error_output_do_not_expose_credentials(workspace, monkeypatch, capsys):
    commands = []

    class FakeProcess:
        def __init__(self, cmd, **kwargs):
            commands.append(cmd)
            self.stdout = io.BytesIO(
                ("failed https://cdn.example/a?token=" + CIVITAI + chr(10)
                 + "Authorization: Bearer " + CIVITAI + chr(10) + HF + chr(10)).encode()
            )

        def poll(self):
            return 1

    monkeypatch.setattr(subprocess, "Popen", FakeProcess)
    mgr = mm.ModelManager(disk_headroom_bytes=0)
    part = workspace / ".model.safetensors.part"
    with pytest.raises(RuntimeError) as err:
        mgr._download_with_aria2(
            "job", "/usr/bin/aria2c", CDN + f"&api_key={HF}", part, workspace, 10, threading.Event()
        )
    assert len(commands) == 1
    assert commands[0][-1] == CDN
    for secret in (CIVITAI, HF):
        assert not any(secret in arg for arg in commands[0])
        assert secret not in str(err.value)
    mgr._jobs["job"] = {"job_id": "job", "created_at": ""}
    mgr._update_job("job", persist=True, status="error", error=f"failed {CIVITAI} {HF}")
    _assert_clean(workspace, CIVITAI, HF)
    captured = capsys.readouterr()
    assert CIVITAI not in captured.out + captured.err


def test_previously_persisted_download_urls_are_cleaned_on_load(workspace):
    mgr = mm.ModelManager(disk_headroom_bytes=0)
    state = mgr._state_file()
    state.write_text(json.dumps([{
        "job_id": "old",
        "status": "cancelled",
        "download_url": f"https://civitai.com/api/download/models/1?token={CIVITAI}",
        "preview_url": f"https://image.civitai.com/a.jpg?token={CIVITAI}",
        "civitai_url": f"https://civitai.com/models/1?api_key={CIVITAI}",
        "error": f"failed ?token={CIVITAI}",
    }]))
    jobs = mgr.list_downloads()
    assert jobs[0]["download_url"] == "https://civitai.com/api/download/models/1"
    assert CIVITAI not in json.dumps(jobs)
    _assert_clean(workspace, CIVITAI)


def _wait_legacy(mgr, job_id):
    deadline = time.time() + 5
    while time.time() < deadline:
        job = mgr.get_job(job_id)
        if job and job["status"] in ("completed", "error"):
            return job
        time.sleep(0.02)
    raise AssertionError("legacy download did not finish")


@pytest.mark.parametrize("target", [CDN, "http://civitai.com/file", "https://civitai.com:8443/file"])
def test_legacy_downloader_strips_credentials_on_redirect(workspace, monkeypatch, target):
    seen = []

    def handler(req):
        seen.append(req)
        if len(seen) == 1:
            sep = "&" if "?" in target else "?"
            return httpx.Response(302, headers={"location": target + f"{sep}token={CIVITAI}"})
        return _response()

    real = httpx.Client
    monkeypatch.setattr(dl.httpx, "Client", lambda *a, **kw: real(*a, **{**kw, "transport": httpx.MockTransport(handler)}))
    mgr = dl.DownloadManager()
    job = _wait_legacy(mgr, mgr.start_civitai_download("123", filename="legacy.safetensors")["job_id"])
    assert job["status"] == "completed", job.get("error")
    assert seen[0].headers.get("authorization") == f"Bearer {CIVITAI}"
    assert seen[1].headers.get("authorization") is None
    assert str(seen[1].url) == target


@pytest.mark.parametrize("filename", ["../outside.safetensors", "/tmp/plinth-outside.safetensors", "sub/model.safetensors", "..", "sub" + chr(92) + "model.safetensors"])
def test_legacy_downloader_rejects_filenames_outside_checkpoint_directory(workspace, monkeypatch, filename):
    def forbidden(*args, **kwargs):
        raise AssertionError("download thread must not start")

    monkeypatch.setattr(dl.threading.Thread, "start", forbidden)
    mgr = dl.DownloadManager()
    with pytest.raises(ValueError, match="Invalid model filename"):
        mgr.start_civitai_download("123", filename=filename)
    assert mgr.list_jobs() == []
