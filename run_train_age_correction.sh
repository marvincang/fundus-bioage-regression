#!/usr/bin/env bash
set -euo pipefail

# Activate or point directly to your mspde conda environment
PYTHON="python"

for loss in smooth_l1 weighted_smooth_l1 coral focal_coral focal_r; do
  for seed in 14 25 42; do
    run_id="${loss}_s${seed}"
    # if [ -f "checkpoints/${run_id}/age_correction.pkl" ]; then
    #   echo "[SKIP] ${run_id} already completed."
    #   continue
    # fi
    echo "[RUN] ${run_id}"
    "$PYTHON" train-age-correction.py --run-id "$run_id"
  done
done