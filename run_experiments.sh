#!/usr/bin/env bash
set -euo pipefail

# Activate or point directly to your mspde conda environment
PYTHON="python"

echo "=== 1. Core 3-Seed Loss Ablation ==="
for loss in smooth_l1 weighted_smooth_l1 coral focal_coral focal_r; do
  for seed in 14 25 42; do
    run_id="${loss}_s${seed}"
    if [ -f "checkpoints/${run_id}/summary.json" ]; then
      echo "[SKIP] ${run_id} already completed."
      continue
    fi
    echo "[RUN] ${run_id}"
    "$PYTHON" train.py --loss-fn "$loss" --seed "$seed" --run-id "$run_id"
  done
done

# echo "=== 2. Focal-CORAL Diagnostic Sensitivity Runs (seed=42) ==="
# for step in 2 5; do
#   run_id="focal_coral_step${step}_s42"
#   [ -f "checkpoints/${run_id}/summary.json" ] && continue
#   "$PYTHON" train.py --loss-fn focal_coral --seed 42 --bin-step "$step" --gamma 1.0 --run-id "$run_id"
# done

# for gamma in 0.5 2.0; do
#   run_id="focal_coral_g${gamma}_s42"
#   [ -f "checkpoints/${run_id}/summary.json" ] && continue
#   "$PYTHON" train.py --loss-fn focal_coral --seed 42 --bin-step 3 --gamma "$gamma" --run-id "$run_id"
# done

# echo "=== 3. Focal-R Diagnostic Sensitivity Runs (seed=42) ==="
# for step in 2 5; do
#   run_id="focal_r_step${step}_s42"
#   [ -f "checkpoints/${run_id}/summary.json" ] && continue
#   "$PYTHON" train.py --loss-fn focal_r --seed 42 --bin-step "$step" --gamma 1.0 --run-id "$run_id"
# done

# for gamma in 0.5 2.0; do
#   run_id="focal_r_g${gamma}_s42"
#   [ -f "checkpoints/${run_id}/summary.json" ] && continue
#   "$PYTHON" train.py --loss-fn focal_r --seed 42 --bin-step 3 --gamma "$gamma" --run-id "$run_id"
# done

echo "=== 4. Aggregate Results & Statistical Tests ==="
"$PYTHON" evaluate.py --runs-dir ./checkpoints --out-dir ./results

echo "Done! Next: install matplotlib & opencv-python if needed, then run CLAHE ablation, RAG eval, and src/visualize.py."
