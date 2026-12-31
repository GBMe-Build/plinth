#!/usr/bin/env bash
set -euo pipefail

# Reduce CUDA caching-allocator fragmentation in the native worker (large Hires Fix VAE blocks).
if [ -z "${PYTORCH_CUDA_ALLOC_CONF:-}" ]; then
  export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
elif [[ "${PYTORCH_CUDA_ALLOC_CONF}" != *expandable_segments* ]]; then
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF},expandable_segments:True"
fi

REPO_URL="https://github.com/GBMe-Build/plinth.git"
if [ -n "${STUDIO_REPO_URL:-}" ]; then REPO_URL="$STUDIO_REPO_URL"; fi
STUDIO_DIR="/workspace/sdxl-lora-studio"
LOG_DIR="/workspace/logs"

mkdir -p \
  /workspace/models/checkpoints \
  /workspace/models/loras \
  /workspace/models/vae \
  /workspace/models/text_encoder \
  /workspace/models/embeddings \
  /workspace/models/upscalers \
  /workspace/lora \
  /workspace/plinth/presets \
  /workspace/plinth/gallery \
  /workspace/plinth/native_extras \
  /workspace/plinth/datasets \
  /workspace/plinth/train_cache \
  "$LOG_DIR"

echo "[Plinth] Ensuring uv is available..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -d "$STUDIO_DIR/.git" ]; then
  echo "[Plinth] Cloning Plinth from $REPO_URL..."
  git clone --depth 1 "$REPO_URL" "$STUDIO_DIR"
else
  echo "[Plinth] Updating Plinth to latest origin/main..."
  git -C "$STUDIO_DIR" fetch --depth 1 origin main && git -C "$STUDIO_DIR" reset --hard origin/main || true
fi

cd "$STUDIO_DIR"

# Ensure aria2c is available for high-speed multi-connection model downloads (non-fatal)
if ! command -v aria2c >/dev/null 2>&1; then
  echo "[Plinth] Installing aria2 for multi-connection model downloads..."
  (apt-get update -qq && apt-get install -y -qq aria2) >/dev/null 2>&1 || echo "[Plinth] aria2 install skipped; using built-in 8-thread downloader."
fi

if [ ! -d "$STUDIO_DIR/.venv" ]; then
  echo "[Plinth] Creating lightweight venv for Plinth web server..."
  uv venv "$STUDIO_DIR/.venv"
fi

uv pip install --python "$STUDIO_DIR/.venv/bin/python" -r "$STUDIO_DIR/requirements.txt"

# Auto-detect the best GPU Python interpreter with CUDA PyTorch installed.
# Works seamlessly on both slim RunPod PyTorch images (runpod/pytorch:...) and legacy containers.
NATIVE_PY=""
for cand in \
  "${PLINTH_NATIVE_PYTHON:-}" \
  /opt/conda/bin/python \
  /usr/local/bin/python3 \
  /usr/local/bin/python \
  /usr/bin/python3 \
  /venv/bin/python \
  /venvs/kohya_ss/bin/python \
  /workspace/kohya_ss/venv/bin/python \
  "$(command -v python3 2>/dev/null || true)"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then
    if "$cand" -c "import torch; assert torch.cuda.is_available() or True" 2>/dev/null; then
      NATIVE_PY="$cand"
      break
    fi
  fi
done

if [ -z "$NATIVE_PY" ]; then
  NATIVE_PY="$(command -v python3 || echo /usr/bin/python3)"
fi

echo "[Plinth] Detected GPU Python: $NATIVE_PY"
export PLINTH_NATIVE_PYTHON="$NATIVE_PY"

# Ensure Plinth Native ML runtime dependencies are available (fast no-op when already installed).
# Core ML packages are installed into the GPU Python if missing; lightweight extras (compel, spandrel, peft)
# are installed into /workspace/plinth/native_extras so container restarts stay instant.
MISSING_CORE="$("$NATIVE_PY" - <<'PY'
import importlib
pkgs = [
    ("diffusers", "diffusers"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate"),
    ("safetensors", "safetensors"),
    ("huggingface_hub", "huggingface_hub"),
    ("hf_transfer", "hf_transfer"),
    ("bitsandbytes", "bitsandbytes"),
    ("PIL", "Pillow"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("tqdm", "tqdm"),
]
missing = []
for mod, pip_name in pkgs:
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(pip_name)
print(" ".join(missing))
PY
)"

if [ -n "$MISSING_CORE" ]; then
  echo "[Plinth] Installing missing ML runtime deps into $NATIVE_PY: $MISSING_CORE"
  uv pip install --python "$NATIVE_PY" $MISSING_CORE || "$NATIVE_PY" -m pip install --no-cache-dir $MISSING_CORE || true
fi

# spandrel is installed with --no-deps, so its own runtime dependencies are NOT pulled in.
# Importing spandrel registers every architecture, and several (DAT/DAT2, HAT, CRAFT, ...) import
# einops; LaMa/RestoreFormer import torchvision; descriptors import typing_extensions.
# Ensure these are importable by the GPU Python (fast no-op when already present); any missing
# ones go into native_extras with --no-deps so torch/torchvision in the GPU Python are never changed.
MISSING_SPANDREL_DEPS="$(PYTHONPATH="/workspace/plinth/native_extras${PYTHONPATH:+:$PYTHONPATH}" "$NATIVE_PY" - <<'PY'
import importlib
missing = []
for mod, pip_name in [
    ("einops", "einops"),
    ("torchvision", "torchvision"),
    ("typing_extensions", "typing_extensions"),
    ("safetensors", "safetensors"),
    ("numpy", "numpy"),
]:
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(pip_name)
print(" ".join(missing))
PY
)"

if [ -n "$MISSING_SPANDREL_DEPS" ]; then
  echo "[Plinth] Installing missing spandrel upscaler deps into /workspace/plinth/native_extras: $MISSING_SPANDREL_DEPS"
  mkdir -p /workspace/plinth/native_extras
  "$NATIVE_PY" -m pip install --no-cache-dir --no-deps --target /workspace/plinth/native_extras $MISSING_SPANDREL_DEPS >/dev/null 2>&1 ||     uv pip install --python "$NATIVE_PY" --no-deps --target /workspace/plinth/native_extras $MISSING_SPANDREL_DEPS >/dev/null 2>&1 ||     echo "[Plinth] WARNING: could not install spandrel deps: $MISSING_SPANDREL_DEPS"
fi

# --no-deps keeps torch/diffusers/transformers from being duplicated into native_extras.
# Compel's only lightweight non-torch dependency is pyparsing, so install it explicitly alongside compel.
if ! PYTHONPATH="/workspace/plinth/native_extras" "$NATIVE_PY" -c "import compel, pyparsing, spandrel, peft" 2>/dev/null; then
  echo "[Plinth] Installing Plinth Native extras (compel, pyparsing, spandrel, peft) into /workspace/plinth/native_extras..."
  "$NATIVE_PY" -m pip install --no-cache-dir --no-deps --target /workspace/plinth/native_extras compel pyparsing spandrel peft >/dev/null 2>&1 || \
    echo "[Plinth] Native extras install skipped (built-in fallbacks remain active)."
fi
# Make sure pyparsing is present even if compel itself was already importable from the GPU Python.
if ! PYTHONPATH="/workspace/plinth/native_extras" "$NATIVE_PY" -c "import pyparsing" 2>/dev/null; then
  "$NATIVE_PY" -m pip install --no-cache-dir --no-deps --target /workspace/plinth/native_extras pyparsing >/dev/null 2>&1 || true
fi
if ! PYTHONPATH="/workspace/plinth/native_extras" "$NATIVE_PY" -c "import spandrel" 2>/tmp/plinth_spandrel_import.err; then
  echo "[Plinth] WARNING: spandrel is not importable; Upscale and spandrel upscalers will fail. Reason:"
  tail -n 3 /tmp/plinth_spandrel_import.err 2>/dev/null || true
fi
if ! PYTHONPATH="/workspace/plinth/native_extras" "$NATIVE_PY" -c "import compel" 2>/tmp/plinth_compel_import.err; then
  echo "[Plinth] WARNING: Compel is not importable; Generate will use the Diffusers prompt encoder. Reason:"
  tail -n 3 /tmp/plinth_compel_import.err 2>/dev/null || true
fi

# Ensure OpenCV (cv2) is importable by GPU Python for YuNet/SFace face detection & Experimental Training.
# Install opencv-python-headless with --no-deps into native_extras so torch and numpy are never modified.
# 4.10.0.84 supports both numpy 1.x and numpy 2.x.
if ! PYTHONPATH="/workspace/plinth/native_extras${PYTHONPATH:+:$PYTHONPATH}" "$NATIVE_PY" -c "import cv2" 2>/dev/null; then
  NP_VER="$("$NATIVE_PY" -c "import numpy; print(numpy.__version__)" 2>/dev/null || echo "unknown")"
  echo "[Plinth] Installing opencv-python-headless==4.10.0.84 into /workspace/plinth/native_extras (--no-deps, numpy=$NP_VER)..."
  mkdir -p /workspace/plinth/native_extras
  "$NATIVE_PY" -m pip install --no-cache-dir --no-deps --target /workspace/plinth/native_extras "opencv-python-headless==4.10.0.84" >/dev/null 2>&1 || \
    uv pip install --python "$NATIVE_PY" --no-deps --target /workspace/plinth/native_extras "opencv-python-headless==4.10.0.84" >/dev/null 2>&1 || \
    echo "[Plinth] WARNING: could not install opencv-python-headless into /workspace/plinth/native_extras"
fi
if ! PYTHONPATH="/workspace/plinth/native_extras${PYTHONPATH:+:$PYTHONPATH}" "$NATIVE_PY" -c "import cv2" 2>/tmp/plinth_cv2_import.err; then
  echo "[Plinth] WARNING: cv2 is not importable; YuNet/SFace gates and Experimental Training will be unavailable. Reason:"
  tail -n 3 /tmp/plinth_cv2_import.err 2>/dev/null || true
fi

# Pre-cache lightweight (~230 KB) OpenCV YuNet ONNX face detector for ADetailer-level Face Detailer
YUNET_DIR="/workspace/models/face_detection"
YUNET_FILE="$YUNET_DIR/face_detection_yunet_2023mar.onnx"
if [ ! -s "$YUNET_FILE" ]; then
  mkdir -p "$YUNET_DIR"
  curl -fsSL --max-time 15 \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    -o "$YUNET_FILE.tmp" && mv "$YUNET_FILE.tmp" "$YUNET_FILE" || \
    rm -f "$YUNET_FILE.tmp"
fi

# Pre-cache lightweight OpenCV SFace ONNX recognizer for auto best-epoch face-likeness scoring
SFACE_FILE="$YUNET_DIR/face_recognition_sface_2021dec.onnx"
if [ ! -s "$SFACE_FILE" ]; then
  mkdir -p "$YUNET_DIR"
  curl -fsSL --max-time 30 \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx" \
    -o "$SFACE_FILE.tmp" && mv "$SFACE_FILE.tmp" "$SFACE_FILE" || \
    rm -f "$SFACE_FILE.tmp"
fi

echo "[Plinth] Starting Plinth Native on port 8080..."
export STUDIO_WORKSPACE_ROOT="/workspace"
"$STUDIO_DIR/.venv/bin/uvicorn" app.main:app --host 0.0.0.0 --port 8080 > "$LOG_DIR/studio.log" 2>&1 &
STUDIO_PID=$!

echo "[Plinth] Service launched:"
echo "  - Plinth Native (port 8080) PID=$STUDIO_PID (log: $LOG_DIR/studio.log)"

# Keep container alive while Plinth runs
wait "$STUDIO_PID"
