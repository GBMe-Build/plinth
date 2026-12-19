#!/usr/bin/env bash
set -euo pipefail

FORGE_DIR="/workspace/forge-neo"
MODELS_ROOT="/workspace/models"
LOG_DIR="/workspace/logs"
mkdir -p "$MODELS_ROOT/checkpoints" "$MODELS_ROOT/vae" "$MODELS_ROOT/loras" "$LOG_DIR"

echo "[Forge Neo] Ensuring uv is installed..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -d "$FORGE_DIR/.git" ]; then
  echo "[Forge Neo] Cloning Haoming02/sd-webui-forge-classic (branch: neo)..."
  git clone --depth 1 --branch neo https://github.com/Haoming02/sd-webui-forge-classic.git "$FORGE_DIR"
else
  echo "[Forge Neo] Updating existing Forge Neo checkout..."
  git -C "$FORGE_DIR" pull --ff-only || true
fi

cd "$FORGE_DIR"

if [ ! -d "$FORGE_DIR/.venv" ]; then
  echo "[Forge Neo] Creating isolated Python 3.13 uv virtual environment..."
  uv venv --python 3.13 "$FORGE_DIR/.venv"
fi

# Symlink shared model folders so checkpoints, VAEs, and Kohya LoRA epochs appear immediately
mkdir -p "$FORGE_DIR/models"
link_model_dir() {
  local forge_sub="$1"
  local shared_target="$2"
  local target_link="$FORGE_DIR/models/$forge_sub"
  if [ -d "$target_link" ] && [ ! -L "$target_link" ]; then
    rm -rf "$target_link"
  fi
  ln -sfn "$shared_target" "$target_link"
}
link_model_dir "Stable-diffusion" "$MODELS_ROOT/checkpoints"
link_model_dir "Lora" "$MODELS_ROOT/loras"
link_model_dir "VAE" "$MODELS_ROOT/vae"

echo "[Forge Neo] Installing Python dependencies into Forge Neo venv..."
export VIRTUAL_ENV="$FORGE_DIR/.venv"
export PATH="$FORGE_DIR/.venv/bin:$PATH"
export PYTHON="$FORGE_DIR/.venv/bin/python"

if [ -f "$FORGE_DIR/requirements_versions.txt" ]; then
  uv pip install --python "$FORGE_DIR/.venv/bin/python" -r "$FORGE_DIR/requirements_versions.txt" || true
elif [ -f "$FORGE_DIR/requirements.txt" ]; then
  uv pip install --python "$FORGE_DIR/.venv/bin/python" -r "$FORGE_DIR/requirements.txt" || true
fi

echo "[Forge Neo] Launching Forge Neo on 0.0.0.0:7860..."
exec "$FORGE_DIR/.venv/bin/python" launch.py \
  --listen \
  --port 7860 \
  --enable-insecure-extension-access \
  --skip-python-version-check \
  --no-download-sd-model \
  --cuda-malloc
