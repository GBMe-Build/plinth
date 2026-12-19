#!/usr/bin/env bash
set -euo pipefail

FORGE_DIR="/workspace/forge-neo"
MODELS_ROOT="/workspace/models"
LOG_DIR="/workspace/logs"
mkdir -p "$MODELS_ROOT/checkpoints" "$MODELS_ROOT/vae" "$MODELS_ROOT/text_encoder" "$MODELS_ROOT/loras" "$LOG_DIR"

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

# Override container-level UV_PYTHON_DOWNLOADS=never so uv can fetch Python 3.13
export UV_PYTHON_DOWNLOADS=automatic
unset UV_NO_PYTHON_DOWNLOADS || true

if [ ! -d "$FORGE_DIR/.venv" ] || [ ! -x "$FORGE_DIR/.venv/bin/python" ]; then
  echo "[Forge Neo] Ensuring Python 3.13 is available via uv..."
  uv python install 3.13
  echo "[Forge Neo] Creating isolated Python 3.13 uv virtual environment (with pip seeded)..."
  rm -rf "$FORGE_DIR/.venv"
  uv venv --seed --python 3.13 "$FORGE_DIR/.venv"
elif ! "$FORGE_DIR/.venv/bin/python" -m pip --version >/dev/null 2>&1; then
  echo "[Forge Neo] Existing venv is missing pip; seeding pip automatically..."
  if ! uv pip install --python "$FORGE_DIR/.venv/bin/python" pip; then
    echo "[Forge Neo] Recreating Python 3.13 venv with --seed..."
    uv python install 3.13
    rm -rf "$FORGE_DIR/.venv"
    uv venv --seed --python 3.13 "$FORGE_DIR/.venv"
  fi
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
link_model_dir "text_encoder" "$MODELS_ROOT/text_encoder"

echo "[Forge Neo] Installing Python dependencies into Forge Neo venv..."
export VIRTUAL_ENV="$FORGE_DIR/.venv"
export PATH="$FORGE_DIR/.venv/bin:$PATH"
export PYTHON="$FORGE_DIR/.venv/bin/python"

# Pre-install CUDA 12.8 PyTorch into the Forge Neo venv before launching
if ! "$FORGE_DIR/.venv/bin/python" -c "import torch; assert torch.version.cuda is not None" >/dev/null 2>&1; then
  echo "[Forge Neo] Installing PyTorch (CUDA 12.8) into Forge Neo venv..."
  uv pip install --python "$FORGE_DIR/.venv/bin/python" torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
else
  echo "[Forge Neo] CUDA PyTorch already installed in Forge Neo venv."
fi

if [ -f "$FORGE_DIR/requirements_versions.txt" ]; then
  uv pip install --python "$FORGE_DIR/.venv/bin/python" -r "$FORGE_DIR/requirements_versions.txt" || true
elif [ -f "$FORGE_DIR/requirements.txt" ]; then
  uv pip install --python "$FORGE_DIR/.venv/bin/python" -r "$FORGE_DIR/requirements.txt" || true
fi

# Pre-install the extensions from the original Forge Neo setup:
#   CivitAI Browser Neo  https://github.com/eduardoabreu81/sd-civitai-browser-neo
#   NeoMerger            https://github.com/AkiumAI/NeoMerger
# Each extension's install.py runs automatically when Forge Neo launches and
# installs any missing Python requirements into the Forge Neo venv.
# Failures here are logged but never block Forge Neo from starting.
EXT_DIR="$FORGE_DIR/extensions"
mkdir -p "$EXT_DIR"
install_extension() {
  local name="$1" url="$2" dest="$EXT_DIR/$1"
  if [ -d "$dest/.git" ]; then
    echo "[Forge Neo] Updating extension $name..."
    git -C "$dest" pull --ff-only || echo "[Forge Neo] Warning: could not update $name; keeping existing copy."
  elif [ -e "$dest" ]; then
    echo "[Forge Neo] $dest exists but is not a git checkout; leaving it as is."
  else
    echo "[Forge Neo] Installing extension $name from $url..."
    git clone --depth 1 "$url" "$dest" || { echo "[Forge Neo] Warning: could not install $name."; rm -rf "$dest"; }
  fi
}
install_extension "sd-civitai-browser-neo" "https://github.com/eduardoabreu81/sd-civitai-browser-neo.git" || true
install_extension "NeoMerger" "https://github.com/AkiumAI/NeoMerger.git" || true

echo "[Forge Neo] Launching Forge Neo on 0.0.0.0:7860 with API enabled..."
exec "$FORGE_DIR/.venv/bin/python" launch.py \
  --api \
  --listen \
  --port 7860 \
  --enable-insecure-extension-access \
  --skip-python-version-check \
  --cuda-malloc
