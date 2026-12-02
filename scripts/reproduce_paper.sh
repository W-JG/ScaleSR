#!/usr/bin/env bash
# Reproduce the scores of ScaleSR on the 2 test sets of the paper, Syn4K-50 and SynMix-2K8K.
# Before: bash scripts/download_weights.sh and pip install pyiqa==0.1.15.post2 -c requirements.txt
#
# For each test set:
#   1. download it from Hugging Face into datasets/<set>/ (skipped when that folder exists);
#   2. restore every LQ image with ScaleSR-Full into results/paper/<set>/;
#   3. compute the 12 metrics into results/paper/<set>.csv; its last row holds the means of the paper's tables,
#      which are also printed at the end.
#
#   --sr       (evaluate.py) Folder of the restored images.
#   --gt       (evaluate.py) Folder of the ground-truth images, with the same file names.
#   --output   (evaluate.py) CSV file of the scores: one row per image and the means in the last row.
#
# SynMix-2K8K has outputs of up to 7680 pixels per side: on a GPU with less than 48 GB, add --offload to the
# inference.py command.
set -euo pipefail
cd "$(dirname "$0")/.."

for SET in Syn4K-50 SynMix-2K8K; do
  # 1. Download and unzip the test set
  if [ ! -d "datasets/$SET" ]; then
    hf download wangjg333/ScaleSR-TestSets "$SET.zip" \
      --repo-type dataset \
      --local-dir datasets
    unzip -q "datasets/$SET.zip" -d datasets
  fi

  # 2. Restore every LQ image
  python inference.py \
    --model weights/ScaleSR-Full \
    --input "datasets/$SET/LQ" \
    --output "results/paper/$SET"

  # 3. Compute the 12 metrics
  python scripts/evaluate.py \
    --sr "results/paper/$SET" \
    --gt "datasets/$SET/HQ" \
    --output "results/paper/$SET.csv"
done
