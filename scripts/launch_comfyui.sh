#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export VHS_FORCE_FFMPEG_PATH="$("$PROJECT_DIR/venv/bin/python" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"

mkdir -p "$PROJECT_DIR/output/comfy_raw"

exec "$PROJECT_DIR/venv/bin/python" "$PROJECT_DIR/ComfyUI/main.py" \
  --enable-manager \
  --lowvram \
  --listen 127.0.0.1 \
  --port 8188 \
  --output-directory "$PROJECT_DIR/output/comfy_raw"
