#!/usr/bin/env bash
# Download ScaleSR-Full (about 16 GB) from Hugging Face into weights/ScaleSR-Full.
# ScaleSR-Full needs no base model and is what scripts/run.sh uses.
# For variant B (the ScaleSR LoRA on top of SenseNova-U1.5), see "2. Download the weights" in the README.
#
#   --include     Only the ScaleSR-Full folder of the repository.
#   --local-dir   Where it is saved: the folder lands in weights/ScaleSR-Full.
set -euo pipefail
cd "$(dirname "$0")/.."

hf download wangjg333/ScaleSR \
  --include "ScaleSR-Full/*" \
  --local-dir weights
