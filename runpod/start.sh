#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/GBMe-Build/sdxl-lora-studio.git"
if [ -n "${STUDIO_REPO_URL:-}" ]; then REPO_URL="$STUDIO_REPO_URL"; fi
STUDIO_DIR="/workspace/sdxl-lora-studio"
LOG_DIR="/workspace/logs"

mkdir -p /workspace/models/checkpoints /workspace/models/vae /workspace/models/loras /workspace/lora "$LOG_DIR"

echo "[Studio] Ensuring uv is available..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -d "$STUDIO_DIR/.git" ]; then
  echo "[Studio] Cloning SDXL LoRA Studio from $REPO_URL..."
  git clone --depth 1 "$REPO_URL" "$STUDIO_DIR"
else
  echo "[Studio] Pulling latest SDXL LoRA Studio..."
  git -C "$STUDIO_DIR" pull --ff-only || true
fi

cd "$STUDIO_DIR"

if [ ! -d "$STUDIO_DIR/.venv" ]; then
  echo "[Studio] Creating lightweight venv for SDXL LoRA Studio..."
  uv venv "$STUDIO_DIR/.venv"
fi

uv pip install --python "$STUDIO_DIR/.venv/bin/python" -r "$STUDIO_DIR/requirements.txt"

# Ensure bitsandbytes & transformers are available in Kohya venv for 4-bit local JoyCaption Beta One
for kohya_py in /venv/bin/python /venvs/kohya_ss/bin/python; do
  if [ -x "$kohya_py" ]; then
    # Only add bitsandbytes if missing; never upgrade/downgrade Kohya's pinned
    # transformers / accelerate.
    if ! "$kohya_py" -c "import bitsandbytes" 2>/dev/null; then
      uv pip install --python "$kohya_py" bitsandbytes || true
      for pkg in transformers accelerate; do
        "$kohya_py" -c "import $pkg" 2>/dev/null || uv pip install --python "$kohya_py" "$pkg" || true
      done
    fi
    break
  fi
done

echo "[Studio] Starting SDXL LoRA Studio on port 8080..."
export STUDIO_WORKSPACE_ROOT="/workspace"
"$STUDIO_DIR/.venv/bin/uvicorn" app.main:app --host 0.0.0.0 --port 8080 > "$LOG_DIR/studio.log" 2>&1 &
STUDIO_PID=$!

echo "[Studio] Starting Forge Neo setup & server on port 7860 in background..."
chmod +x "$STUDIO_DIR/runpod/install_forge_neo.sh"
"$STUDIO_DIR/runpod/install_forge_neo.sh" > "$LOG_DIR/forge-neo.log" 2>&1 &
FORGE_PID=$!

echo "[Studio] Services launched:"
echo "  - SDXL LoRA Studio (port 8080) PID=$STUDIO_PID (log: $LOG_DIR/studio.log)"
echo "  - Forge Neo        (port 7860) PID=$FORGE_PID (log: $LOG_DIR/forge-neo.log)"

# Keep container alive while Studio runs
wait "$STUDIO_PID"
