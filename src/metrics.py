"""Evaluation metrics for retinal biological age estimation.

Computes:
  - Overall MAE (years) & RMSE (years)
  - Tail MAE (<40, 70+, and combined tail)
  - Per-bracket MAE (<40, 40-49, 50-59, 60-69, 70+)
  - Calibration slope (alpha) & intercept (beta) from y_hat = alpha * y + beta
  - Pearson r and R^2
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import r2_score

from config import CFG


def compute_age_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    abs_err = np.abs(y_pred - y_true)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))

    # Calibration slope & intercept: y_pred = slope * y_true + intercept
    if np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8:
        slope, intercept = np.polyfit(y_true, y_pred, deg=1)
        r_val, _ = pearsonr(y_true, y_pred)
    else:
        slope, intercept, r_val = 0.0, float(np.mean(y_pred)), 0.0

    r2 = float(r2_score(y_true, y_pred))

    # Tail brackets (<40 and >=70)
    young_mask = y_true < CFG["tail_young_max"]
    old_mask = y_true >= CFG["tail_old_min"]
    tail_mask = young_mask | old_mask

    mae_young = float(np.mean(abs_err[young_mask])) if young_mask.any() else float("nan")
    mae_old = float(np.mean(abs_err[old_mask])) if old_mask.any() else float("nan")
    mae_tail = float(np.mean(abs_err[tail_mask])) if tail_mask.any() else float("nan")

    metrics: Dict[str, float] = {
        "mae": mae,
        "rmse": rmse,
        "tail_mae": mae_tail,
        "mae_lt40": mae_young,
        "mae_ge70": mae_old,
        "cal_slope": float(slope),
        "cal_intercept": float(intercept),
        "pearson_r": float(r_val),
        "r2": r2,
    }

    # Per-bracket MAE
    bins = CFG["eval_bins"]
    labels = CFG["eval_labels"]
    for i, label in enumerate(labels):
        mask = (y_true >= bins[i]) & (y_true < bins[i + 1])
        metrics[f"mae_{label}"] = float(np.mean(abs_err[mask])) if mask.any() else float("nan")

    return metrics
