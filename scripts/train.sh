#!/usr/bin/env bash
# Train ScaleSR on two GPUs at the settings of the paper (see docs/TRAINING.md).
# Arguments after the script go to train.py: configuration overrides such as paths.output_dir=results/my_run,
# or --resume to continue the latest run. Another port when 29500 is taken: MASTER_PORT=29600 bash scripts/train.sh
#
#   --main_process_port   Port on which the two processes communicate. Default: 29500, or MASTER_PORT when set.
#   --num_processes       Number of GPUs: 2, as in the paper.
#   --multi_gpu           One process per GPU.
#   --mixed_precision     bf16, as in the paper.
#   --config              The training configuration; any of its values can be overridden as key=value.
set -euo pipefail
cd "$(dirname "$0")/.."

exec accelerate launch \
  --main_process_port "${MASTER_PORT:-29500}" \
  --num_processes 2 \
  --multi_gpu \
  --mixed_precision bf16 \
  train.py \
  --config configs/scalesr_train.yaml \
  "$@"
