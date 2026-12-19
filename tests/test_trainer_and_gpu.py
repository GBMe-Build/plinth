"""Unit tests for GPU detection, Forge Neo epoch symlinking, and Kohya log parsing."""

from __future__ import annotations

from pathlib import Path

from app.services.gpu import detect_gpu, get_memory_profile
from app.services.trainer import (
    EPOCH_RE,
    LOSS_RE,
    STEP_RE,
    build_forge_prompt,
    sync_epochs_to_forge,
)


def test_gpu_profiles():
    info = detect_gpu()
    assert "label" in info
    assert "memory_profile" in info

    assert get_memory_profile(48.0)["train_batch_size"] == 2
    assert get_memory_profile(24.0)["train_batch_size"] == 1
    assert get_memory_profile(12.0)["full_bf16"] is True


def test_sync_epochs_to_forge_and_prompt(temp_workspace: Path):
    out_dir = temp_workspace / "lora" / "demo" / "output"
    out_dir.mkdir(parents=True)
    ep1 = out_dir / "demo-000001.safetensors"
    ep1.write_bytes(b"fake-safetensors-data")

    epochs = sync_epochs_to_forge("demo", out_dir)
    assert len(epochs) == 1
    link = Path(epochs[0]["forge_path"])
    assert link.is_symlink()
    assert link.resolve() == ep1.resolve()

    prompt = build_forge_prompt(ep1.name, "ohwx woman", "pony", weight=0.8)
    assert prompt.startswith("<lora:demo-000001:0.8>, ohwx woman, photo, realistic")


def test_kohya_log_regexes():
    line = "steps:  25%|██▌       | 560/2240 [04:12<12:36,  2.22it/s, avr_loss=0.0842]"
    m_step = STEP_RE.search(line)
    m_loss = LOSS_RE.search(line)
    assert m_step and int(m_step.group(1)) == 560 and int(m_step.group(2)) == 2240
    assert m_loss and abs(float(m_loss.group(1)) - 0.0842) < 1e-6

    m_ep = EPOCH_RE.search("epoch 4/10")
    assert m_ep and int(m_ep.group(1)) == 4 and int(m_ep.group(2)) == 10
