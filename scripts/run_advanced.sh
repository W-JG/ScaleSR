#!/usr/bin/env bash
# All options of inference.py, each written out at its default (the settings of the paper).
# Change a value, or add an optional flag as a new line, then run: bash scripts/run_advanced.sh
# The speed and memory of each mode are under "Advanced Usage" in the README.
#
#   --model        Weights: the ScaleSR-Full folder (variant A), or the ScaleSR-LoRA folder together with
#                  --base-model (variant B). Default: wangjg333/ScaleSR/ScaleSR-Full, downloaded from Hugging Face.
#   --base-model   Variant B only: the SenseNova-U1.5-8B-MoT folder. Default: none.
#   --weights      A ScaleSR LoRA weight file from training, used with --base-model instead of --model. Default: none.
#   --input        An image or a folder of images (png, jpg, jpeg, webp, bmp). Required.
#   --output       Folder for the results, saved as PNG files named after the inputs. Required.
#   --upscale      Upscaling factor, from 1 to 4. Default: 4.
#   --color-fix    Matches the colours of the output to the input: adain, or none to turn it off. Default: adain.
#   --device       GPU to run on. Default: cuda:0.
#   --offload      Keeps the layers in CPU memory: the same outputs with far less GPU memory (4K on an 8 GB GPU).
#                  Default: off.
#   --fast         Compiles the decoder layers: about 1.4× faster from 4K, nearly the same outputs. Not together
#                  with --offload or --no-compile. Default: off.
#   --no-compile   Runs without runtime compilation, for systems without a compiler: nearly the same outputs,
#                  slower at large sizes. Default: off.
#
# Variant B: replace the --model line below with these two lines
#   --model weights/ScaleSR-LoRA \
#   --base-model weights/SenseNova-U1.5-8B-MoT \
set -euo pipefail
cd "$(dirname "$0")/.."

python inference.py \
  --model weights/ScaleSR-Full \
  --input examples \
  --output results \
  --upscale 4 \
  --color-fix adain \
  --device cuda:0
