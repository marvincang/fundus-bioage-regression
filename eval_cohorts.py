"""Run the best trained model on the testing split and export metrics per cohort to CSV.

Usage:
    python eval_cohorts.py
    python eval_cohorts.py --checkpoint checkpoints/coral_s42/best_model.pth --split test
    python eval_cohorts.py --checkpoint checkpoints/coral_s42/best_model.pth --split both
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader

from config import CFG
from src.dataset import BilateralFundusAgeDataset, build_transforms
from src.models import RETFoundAgeModel
from train import evaluate_loader, select_device

PATHOLOGY_MAP = {
    "N": "Normal (Healthy)",
    "D": "Diabetes",
    "G": "Glaucoma",
    "C": "Cataract",
    "A": "AMD",
    "H": "Hypertension",
    "M": "Myopia",
    "O": "Other",
}


def compute_cohort_row(group_name: str, cohort_name: str, sub: pd.DataFrame) -> Dict:
    y_true = sub["true_age"].to_numpy(dtype=np.float64)
    y_pred = sub["pred_age"].to_numpy(dtype=np.float64)
    age_gap = y_pred - y_true
    abs_err = np.abs(age_gap)

    if len(sub) >= 2 and np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8:
        slope, intercept = np.polyfit(y_true, y_pred, deg=1)
        r_val, _ = pearsonr(y_true, y_pred)
        r2_val = float(r2_score(y_true, y_pred))
    else:
        slope, intercept, r_val, r2_val = float("nan"), float("nan"), float("nan"), float("nan")

    row = {
        "cohort_group": group_name,
        "cohort": cohort_name,
        "n_patients": int(len(sub)),
        "mean_true_age": float(np.mean(y_true)),
        "mean_pred_age": float(np.mean(y_pred)),
        "mean_age_gap": float(np.mean(age_gap)),
        "std_age_gap": float(np.std(age_gap, ddof=1)) if len(sub) > 1 else 0.0,
        "mae": float(np.mean(abs_err)),
        "rmse": float(np.sqrt(np.mean(age_gap ** 2))),
        "cal_slope": float(slope),
        "cal_intercept": float(intercept),
        "pearson_r": float(r_val),
        "r2": float(r2_val),
    }
    if "sigma_patient" in sub.columns:
        row["mean_sigma_patient"] = float(sub["sigma_patient"].mean())
    return row


def summarize_cohorts(merged: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []

    # 1. Overall
    rows.append(compute_cohort_row("Overall", "All Patients", merged))

    # 2. Age Brackets
    for label in CFG["eval_labels"]:
        sub = merged[merged["age_bracket"] == label]
        if not sub.empty:
            rows.append(compute_cohort_row("Age Bracket", label, sub))

    # 3. Tail vs. Central
    tail_mask = (merged["true_age"] < CFG["tail_young_max"]) | (merged["true_age"] >= CFG["tail_old_min"])
    if tail_mask.any():
        rows.append(compute_cohort_row("Tail Split", "Tail (<40 & 70+)", merged[tail_mask]))
    if (~tail_mask).any():
        rows.append(compute_cohort_row("Tail Split", "Central (40-69)", merged[~tail_mask]))

    # 4. Sex
    if "Patient Sex" in merged.columns:
        for sex in sorted(merged["Patient Sex"].dropna().unique()):
            sub = merged[merged["Patient Sex"] == sex]
            if not sub.empty:
                rows.append(compute_cohort_row("Sex", str(sex), sub))

    # 5. Pathology / Clinical Status (only include cohorts with >= 1 patient)
    for col, label in PATHOLOGY_MAP.items():
        if col in merged.columns:
            sub = merged[merged[col] == 1]
            if not sub.empty:
                rows.append(compute_cohort_row("Pathology", f"{col} - {label}", sub))

    return pd.DataFrame(rows)


def run_split(
    model: RETFoundAgeModel,
    rc: Dict,
    csv_path: Path,
    images_dir: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> pd.DataFrame:
    _, eval_tf = build_transforms(CFG["image_size"])
    ds = BilateralFundusAgeDataset(
        csv_path,
        images_dir,
        eval_tf,
        rc["age_mean"],
        rc["age_std"],
        rc["min_age"],
        rc["max_age"],
        rc["bin_step"],
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    _, pred_df = evaluate_loader(
        model,
        loader,
        device,
        rc["head_type"],
        rc["age_mean"],
        rc["age_std"],
        rc["min_age"],
        rc["bin_step"],
        min_log_var=rc.get("nll_min_log_var", CFG["nll_min_log_var"]),
        max_log_var=rc.get("nll_max_log_var", CFG["nll_max_log_var"]),
    )
    meta_df = pd.read_csv(csv_path)
    return meta_df.merge(pred_df, on="ID")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate best model on test split and export cohort CSV.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(Path(CFG["save_dir"]) / "coral_s42" / "best_model.pth"),
        help="Path to best_model.pth checkpoint.",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["test", "diseased", "both"],
        default="test",
        help="Which split(s) to evaluate: healthy 'test', 'diseased', or 'both'.",
    )
    parser.add_argument("--splits-dir", type=str, default=CFG["splits_dir"])
    parser.add_argument("--out-dir", type=str, default=CFG["results_dir"])
    parser.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    parser.add_argument("--num-workers", type=int, default=CFG["num_workers"])
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    ckpt_path = Path(args.checkpoint)
    splits_dir = Path(args.splits_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    rc = ckpt["run_config"]
    images_dir = Path(CFG["processed_raw_dir"] if rc["stream"] == "raw" else CFG["processed_clahe_dir"])

    model = RETFoundAgeModel(
        weights_path=None,
        head_type=rc["head_type"],
        num_classes=rc["num_classes"],
        proj_dim=CFG["proj_dim"],
        dropout=CFG["dropout"],
        unfreeze_from_block=rc["unfreeze_from_block"],
        model_name=CFG["model_name"],
        drop_path_rate=CFG["drop_path_rate"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    split_files = []
    if args.split in {"test", "both"}:
        split_files.append(("test", splits_dir / "test.csv"))
    if args.split in {"diseased", "both"}:
        split_files.append(("diseased", splits_dir / "diseased_eval.csv"))

    for split_name, csv_path in split_files:
        merged = run_split(
            model, rc, csv_path, images_dir, device, args.batch_size, args.num_workers
        )
        cohort_df = summarize_cohorts(merged)

        pred_out = out_dir / f"{split_name}_patient_predictions_{rc['run_id']}.csv"
        cohort_out = out_dir / f"{split_name}_cohort_metrics_{rc['run_id']}.csv"

        merged.to_csv(pred_out, index=False)
        cohort_df.to_csv(cohort_out, index=False)

        print(f"\n=== Cohort Metrics ({split_name} | {rc['run_id']}) -> {cohort_out} ===")
        print(cohort_df.to_csv(index=False))


if __name__ == "__main__":
    main()
