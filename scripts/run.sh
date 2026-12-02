#!/usr/bin/env bash
# Restore images ×4 with ScaleSR-Full at the settings of the paper.
# Download the weights first: bash scripts/download_weights.sh
#
#   --model    The ScaleSR-Full folder downloaded by scripts/download_weights.sh.
#   --input    An image or a folder of images (png, jpg, jpeg, webp, bmp). Here: the example image in examples/,
#              the Petronas Towers from SynMix-2K8K (333×512, restored to 1332×2048).
#   --output   Folder for the results, saved as PNG files named after the inputs.
#
# Change --input to restore your own images. This needs a GPU with 24 GB; on a smaller GPU, add --offload
# (see scripts/run_advanced.sh).
set -euo pipefail
cd "$(dirname "$0")/.."

python inference.py \
  --model weights/ScaleSR-Full \
  --input examples \
  --output results
