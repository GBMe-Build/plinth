#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/GBMe-Build/plinth.git"
if [ -n "${STUDIO_REPO_URL:-}" ]; then REPO_URL="$STUDIO_REPO_URL"; fi
STUDIO_DIR="/workspace/sdxl-lora-studio"
LOG_DIR="/workspace/logs"

mkdir -p /workspace/models/checkpoints /workspace/models/vae /workspace/models/text_encoder /workspace/models/loras /workspace/models/upscalers /workspace/lora /workspace/plinth/presets /workspace/plinth/gallery /workspace/plinth/native_extras "$LOG_DIR"

echo "[Plinth] Ensuring uv is available..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -d "$STUDIO_DIR/.git" ]; then
  echo "[Plinth] Cloning Plinth from $REPO_URL..."
  git clone --depth 1 "$REPO_URL" "$STUDIO_DIR"
else
  echo "[Plinth] Pulling latest Plinth..."
  git -C "$STUDIO_DIR" pull --ff-only || true
fi

cd "$STUDIO_DIR"

# Ensure aria2c is available for high-speed multi-connection model downloads (non-fatal)
if ! command -v aria2c >/dev/null 2>&1; then
  echo "[Plinth] Installing aria2 for multi-connection model downloads..."
  (apt-get update -qq && apt-get install -y -qq aria2) >/dev/null 2>&1 || echo "[Plinth] aria2 install skipped; using built-in 8-thread downloader."
fi

if [ ! -d "$STUDIO_DIR/.venv" ]; then
  echo "[Plinth] Creating lightweight venv for Plinth..."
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


# Install lightweight Phase 3 Plinth Native extras (compel, spandrel) into an isolated overlay
# (/workspace/plinth/native_extras) so Kohya's pinned torch/diffusers/transformers are NEVER touched.
for kohya_py in /workspace/kohya_ss/venv/bin/python /venvs/kohya_ss/bin/python /venv/bin/python; do
  if [ -x "$kohya_py" ]; then
    if ! PYTHONPATH="/workspace/plinth/native_extras" "$kohya_py" -c "import compel, spandrel" 2>/dev/null; then
      echo "[Plinth] Installing lightweight native extras (compel, spandrel) into /workspace/plinth/native_extras..."
      "$kohya_py" -m pip install --no-cache-dir --no-deps --target /workspace/plinth/native_extras compel pyparsing spandrel >/dev/null 2>&1 || \
        echo "[Plinth] Native extras install skipped (built-in weighted prompt & Lanczos fallback remain active)."
    fi
    break
  fi
done

echo "[Plinth] Starting Plinth on port 8080..."
export STUDIO_WORKSPACE_ROOT="/workspace"
"$STUDIO_DIR/.venv/bin/uvicorn" app.main:app --host 0.0.0.0 --port 8080 > "$LOG_DIR/studio.log" 2>&1 &
STUDIO_PID=$!

echo "[Plinth] Starting Forge Neo setup & server on port 7860 (streaming to Container Logs + $LOG_DIR/forge-neo.log)..."
chmod +x "$STUDIO_DIR/runpod/install_forge_neo.sh"
"$STUDIO_DIR/runpod/install_forge_neo.sh" 2>&1 | tee -a "$LOG_DIR/forge-neo.log" &
FORGE_PID=$!

echo "[Plinth] Services launched:"
echo "  - Plinth    (port 8080) PID=$STUDIO_PID (log: $LOG_DIR/studio.log)"
echo "  - Forge Neo (port 7860) PID=$FORGE_PID (log: $LOG_DIR/forge-neo.log + Container Logs)"

# Keep container alive while Plinth runs
wait "$STUDIO_PID"
