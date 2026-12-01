#!/usr/bin/env bash
# ComfyUI on a GTX 16xx / MX card with the cuDNN errata file (Linux).
# Usage: edit COMFYUI_DIR and PYTHON (or export them), then:  bash comfyui.sh [your usual ComfyUI arguments]
#
# Before using it, check that the file applies to the PyTorch/cuDNN that ComfyUI loads (it needs cuDNN 9.10.2 = 91002):
#   "$PYTHON" /path/to/gtx16-fp16-fix/repro_fp16_conv_nan.py
#
# ComfyUI runs these cards in fp32 by default, so the file changes nothing until you ask for fp16:
#   --fp16-vae       VAE in fp16: about half the VAE memory, slower decode at 1024x1024 (see the README)
#   --force-fp16     whole model in fp16: correct with the file, but SLOWER than ComfyUI's default on its own,
#                    because linear layers and attention stay on a slow cuBLAS path (README: "What this does not fix")
#   --fast autotune  cuDNN benchmark mode (read in ComfyUI 0.28.0's source; we tested 0.33.0 and set the same PyTorch switch directly, the flag
#                    itself was not run). Needed for full fp16 speed on some layer sizes; the first run of each new
#                    size pays a one-off search.
COMFYUI_DIR="${COMFYUI_DIR:-/path/to/ComfyUI}"
PYTHON="${PYTHON:-python}"
FIX_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export CUDNN_ERRATA_JSON_FILE="$FIX_DIR/errata_gtx16xx_cudnn91002.json"

cd "$COMFYUI_DIR" || exit 1
exec "$PYTHON" main.py "$@"
