"""Regression tests: chunked model uploads land in the right category folder.

Bug: a LoRA uploaded from the Installed Models page while the "Upload to" picker was
still on its default ("checkpoints") was saved to models/checkpoints, so it never
showed up under LoRAs even though the library recognized it as a LoRA.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def _safetensors(tensors: dict[str, tuple[str, list[int]]], metadata: dict | None = None) -> bytes:
    header: dict = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    for name, (dtype, shape) in tensors.items():
        n = 2
        for d in shape:
            n *= d
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}
        offset += n
    hb = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + b"\0" * offset


def kohya_sdxl_lora() -> bytes:
    return _safetensors(
        {
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight": ("F16", [4, 2048]),
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k.lora_up.weight": ("F16", [2048, 4]),
            "lora_te2_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight": ("F16", [4, 1280]),
        },
        {"ss_base_model_version": "sdxl_base_v1-0"},
    )


def peft_lora() -> bytes:
    return _safetensors(
        {
            "base_model.model.down_blocks.1.attentions.0.to_q.lora_A.weight": ("F16", [4, 640]),
            "base_model.model.down_blocks.1.attentions.0.to_q.lora_B.weight": ("F16", [640, 4]),
        }
    )


def sdxl_checkpoint() -> bytes:
    return _safetensors(
        {
            "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj.weight": ("F16", [6, 2]),
            "model.diffusion_model.input_blocks.0.0.weight": ("F16", [2, 2]),
        }
    )


def standalone_vae() -> bytes:
    return _safetensors(
        {
            "encoder.conv_in.weight": ("F16", [2, 2]),
            "decoder.conv_in.weight": ("F16", [2, 2]),
        }
    )


def chunked_upload(client: TestClient, category: str, filename: str, payload: bytes, chunks: int = 3):
    init = client.post(
        "/api/models/uploads/init",
        json={"category": category, "filename": filename, "size_bytes": len(payload), "overwrite": False},
    )
    assert init.status_code == 200, init.text
    uid = init.json()["upload_id"]
    step = max(1, len(payload) // chunks)
    offset = 0
    while offset < len(payload):
        piece = payload[offset : offset + step]
        r = client.put(
            f"/api/models/uploads/{uid}/chunk",
            params={"offset": offset},
            content=piece,
            headers={"Content-Type": "application/octet-stream"},
        )
        assert r.status_code == 200, r.text
        offset = r.json()["received_bytes"]
    return client.post(f"/api/models/uploads/{uid}/complete", json={"overwrite": False})


def _library(client: TestClient, category: str | None = None) -> dict:
    params = {"category": category} if category else {}
    r = client.get("/api/models/library", params=params)
    assert r.status_code == 200
    return r.json()


def test_chunked_lora_upload_with_default_checkpoints_destination_lands_in_loras(
    client: TestClient, temp_workspace: Path
) -> None:
    payload = kohya_sdxl_lora()
    # The UI's default "Upload to" value is "checkpoints".
    done = chunked_upload(client, "checkpoints", "michael_style.safetensors", payload)
    assert done.status_code == 200, done.text
    body = done.json()
    assert body["ok"] is True
    assert body["category"] == "loras"
    assert body["requested_category"] == "checkpoints"
    assert body["rerouted"] is True

    lora_path = temp_workspace / "models" / "loras" / "michael_style.safetensors"
    assert lora_path.is_file()
    assert lora_path.read_bytes() == payload
    assert Path(body["path"]).resolve() == lora_path.resolve()
    assert not (temp_workspace / "models" / "checkpoints" / "michael_style.safetensors").exists()
    # Staging files are cleaned up.
    assert not list((temp_workspace / "models" / "checkpoints" / ".plinth_uploads").glob("*"))

    loras = _library(client, "loras")
    assert [i["filename"] for i in loras["items"]] == ["michael_style.safetensors"]
    assert loras["items"][0]["category"] == "loras"
    assert _library(client)["counts"]["loras"] == 1
    assert _library(client)["counts"]["checkpoints"] == 0


def test_chunked_lora_upload_to_loras_stays_in_loras(client: TestClient, temp_workspace: Path) -> None:
    payload = peft_lora()
    done = chunked_upload(client, "loras", "peft_style.safetensors", payload, chunks=1)
    assert done.status_code == 200, done.text
    body = done.json()
    assert body["category"] == "loras"
    assert body["rerouted"] is False
    assert (temp_workspace / "models" / "loras" / "peft_style.safetensors").read_bytes() == payload
    assert "peft_style.safetensors" in [i["filename"] for i in _library(client, "loras")["items"]]


@pytest.mark.parametrize("alias", ["lora", "LoRA", " lora "])
def test_upload_init_accepts_lora_alias(client: TestClient, temp_workspace: Path, alias: str) -> None:
    done = chunked_upload(client, alias, "alias_lora.safetensors", kohya_sdxl_lora())
    assert done.status_code == 200, done.text
    assert done.json()["category"] == "loras"
    assert (temp_workspace / "models" / "loras" / "alias_lora.safetensors").is_file()


@pytest.mark.parametrize(
    "requested, expected, maker, filename",
    [
        ("loras", "checkpoints", sdxl_checkpoint, "real_checkpoint.safetensors"),
        ("checkpoints", "vae", standalone_vae, "sdxl_vae.safetensors"),
        ("loras", "vae", standalone_vae, "vae_from_loras.safetensors"),
    ],
)
def test_other_categories_route_by_detected_type(
    client: TestClient, temp_workspace: Path, requested: str, expected: str, maker, filename: str
) -> None:
    done = chunked_upload(client, requested, filename, maker())
    assert done.status_code == 200, done.text
    assert done.json()["category"] == expected
    assert (temp_workspace / "models" / expected / filename).is_file()
    assert not (temp_workspace / "models" / requested / filename).exists()
    assert filename in [i["filename"] for i in _library(client, expected)["items"]]


def test_unknown_safetensors_keeps_requested_folder(client: TestClient, temp_workspace: Path) -> None:
    # Textual-inversion style embedding: not confidently classifiable -> keep chosen folder.
    payload = _safetensors({"emb_params": ("F16", [4, 768])})
    done = chunked_upload(client, "embeddings", "my_embedding.safetensors", payload)
    assert done.status_code == 200, done.text
    assert done.json()["category"] == "embeddings"
    assert (temp_workspace / "models" / "embeddings" / "my_embedding.safetensors").is_file()

    up = chunked_upload(client, "upscalers", "custom_upscaler.safetensors", payload)
    assert up.status_code == 200, up.text
    assert up.json()["category"] == "upscalers"
    assert (temp_workspace / "models" / "upscalers" / "custom_upscaler.safetensors").is_file()


def test_rerouted_upload_respects_conflict_in_detected_folder(client: TestClient, temp_workspace: Path) -> None:
    payload = kohya_sdxl_lora()
    existing = temp_workspace / "models" / "loras" / "dup.safetensors"
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_bytes(b"OLD")
    done = chunked_upload(client, "checkpoints", "dup.safetensors", payload)
    assert done.status_code == 409, done.text
    assert existing.read_bytes() == b"OLD"


def test_invalid_safetensors_lora_upload_still_rejected(client: TestClient, temp_workspace: Path) -> None:
    done = chunked_upload(client, "loras", "broken.safetensors", b"<html>not a model</html>" * 4)
    assert done.status_code == 400
    assert not (temp_workspace / "models" / "loras" / "broken.safetensors").exists()


def test_upload_ui_syncs_destination_with_category_pill() -> None:
    js = (Path(__file__).resolve().parents[1] / "app" / "static" / "models.js").read_text(encoding="utf-8")
    start = js.index('$("installedCategoryPills").querySelectorAll(".chip").forEach((btn) => {')
    block = js[start : start + 1200]
    assert 'uploadSel.value = pillCat' in block
