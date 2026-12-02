#!/usr/bin/env bash
# Download what training needs into the default paths of configs/scalesr_train.yaml (see docs/TRAINING.md):
#   weights/SenseNova-U1.5-8B-MoT   the base model, at the revision of the paper (about 35 GB)
#   data/HFAID/image                the training images, HFAID from RAP-SR (about 8 GB)
# The DINOv3 ConvNeXt-Large weights for the loss cannot be downloaded here: Meta grants them on request.
# ConvNeXtV2-H, the other loss network, is downloaded by timm when training starts.
# Then train with: bash scripts/train.sh
#
#   --revision    The commit of the base model used in the paper.
#   --repo-type   dataset for HFAID (the base model is a model repository).
#   --local-dir   Where the files are saved.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. Base model
hf download sensenova/SenseNova-U1.5-8B-MoT \
  --revision a2462cc1b549bace2c0896143bbbcbb3fa217c76 \
  --local-dir weights/SenseNova-U1.5-8B-MoT

# 2. Training images (skipped when data/HFAID/image exists)
if [ ! -d data/HFAID/image ]; then
  hf download wangjg333/Rap-SR HFAID.zip \
    --repo-type dataset \
    --local-dir data
  python -m zipfile -e data/HFAID.zip data
fi

# 3. DINOv3 weights: check that they are in place
DINOV3=weights/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth
if [ -f "$DINOV3" ]; then
  echo "Ready to train: bash scripts/train.sh"
else
  echo "Still missing: $DINOV3"
  echo "Request access on https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/,"
  echo "download dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth from the link you receive and save it as $DINOV3."
fi
