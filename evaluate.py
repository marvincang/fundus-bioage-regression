"""Aggregate multi-seed test results, run paired statistical tests, and evaluate Retinal Age Gap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from torch.utils.data import DataLoader

from config import CFG
from src.dataset import BilateralFundusAgeDataset, build_transforms
from src.models import RETFoundAgeModel
from train import evaluate_loader, select_device


def aggregate_runs(runs_dir: Path, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict] = []

    for summary_path in sorted(runs_dir.glob("*/summary.json")):
        with open(summary_path, "r") as f:
            s = json.load(f)
        tm = s["test_metrics"]
        vm = s["val_metrics"]
        rows.append({
            "run_id": s["run_id"],
            "loss_fn": s["loss_fn"],
            "stream": s["stream"],
            "bin_step": s["bin_step"],
            "focal_gamma": s["focal_gamma"],
            "seed": s["seed"],
            "best_epoch": s["best_epoch"],
            "val_mae": vm["mae"],
            "test_mae": tm["mae"],
            "test_rmse": tm["rmse"],
            "test_tail_mae": tm["tail_mae"],
            "test_mae_lt40": tm["mae_lt40"],
            "test_mae_ge70": tm["mae_ge70"],
            "test_cal_slope": tm["cal_slope"],
            "test_pearson_r": tm["pearson_r"],
            "test_r2": tm["r2"],
            **{f"test_mae_{b}": tm.get(f"mae_{b}", float("nan")) for b in CFG["eval_labels"]},
        })

    if not rows:
        print(f"No completed runs found in {runs_dir}")
        return pd.DataFrame()

    per_run_df = pd.DataFrame(rows)
    per_run_df.to_csv(out_dir / "per_run_results.csv", index=False)

    group_cols = ["loss_fn", "stream", "bin_step", "focal_gamma"]
    metric_cols = [
        "val_mae", "test_mae", "test_tail_mae", "test_mae_lt40",
        "test_mae_ge70", "test_cal_slope", "test_pearson_r", "test_r2",
    ]

    agg_rows = []
    for keys, grp in per_run_df.groupby(group_cols):
        rec = dict(zip(group_cols, keys))
        rec["n_seeds"] = len(grp)
        for col in metric_cols:
            rec[f"{col}_mean"] = float(grp[col].mean())
            rec[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        agg_rows.append(rec)

    agg_df = pd.DataFrame(agg_rows).sort_values("test_mae_mean")
    agg_df.to_csv(out_dir / "aggregated_results.csv", index=False)

    print("\n=== Aggregated Test Results (Mean ± Std) ===")
    for _, r in agg_df.iterrows():
        print(
            f"{r['loss_fn']:18s} ({r['stream']}, step={int(r['bin_step'])}, g={r['focal_gamma']:.1f}, n={int(r['n_seeds'])}) | "
            f"MAE={r['test_mae_mean']:.2f}±{r['test_mae_std']:.2f} | "
            f"Tail={r['test_tail_mae_mean']:.2f}±{r['test_tail_mae_std']:.2f} | "
            f"Slope={r['test_cal_slope_mean']:.3f} | r={r['test_pearson_r_mean']:.3f} | R²={r['test_r2_mean']:.3f}"
        )

    # Paired Wilcoxon signed-rank test comparing each arm vs smooth_l1 on matched seeds (raw stream)
    _run_paired_wilcoxon(runs_dir, per_run_df, out_dir)
    return per_run_df


def _run_paired_wilcoxon(runs_dir: Path, per_run_df: pd.DataFrame, out_dir: Path) -> None:
    base_runs = per_run_df[(per_run_df["loss_fn"] == "smooth_l1") & (per_run_df["stream"] == "raw")]
    if base_runs.empty:
        return

    base_dfs = [pd.read_csv(runs_dir / rid / "test_predictions.csv") for rid in base_runs["run_id"]]
    base_merged = pd.concat(base_dfs).groupby("ID", as_index=False)[["true_age", "pred_age"]].mean()
    base_merged["abs_err"] = np.abs(base_merged["pred_age"] - base_merged["true_age"])

    stat_rows = []
    for loss_fn in ["weighted_smooth_l1", "focal_r", "beta_nll", "coral", "focal_coral"]:
        default_gamma = CFG["focal_r_gamma"] if loss_fn == "focal_r" else CFG["focal_gamma"]
        arm_runs = per_run_df[
            (per_run_df["loss_fn"] == loss_fn)
            & (per_run_df["stream"] == "raw")
            & (per_run_df["bin_step"] == CFG["coral_bin_step"])
            & (per_run_df["focal_gamma"] == default_gamma)
        ]
        if arm_runs.empty:
            continue
        arm_dfs = [pd.read_csv(runs_dir / rid / "test_predictions.csv") for rid in arm_runs["run_id"]]
        arm_merged = pd.concat(arm_dfs).groupby("ID", as_index=False)[["true_age", "pred_age"]].mean()
        arm_merged["abs_err"] = np.abs(arm_merged["pred_age"] - arm_merged["true_age"])

        both = base_merged.merge(arm_merged, on=["ID", "true_age"], suffixes=("_base", "_arm"))
        diff_all = both["abs_err_arm"] - both["abs_err_base"]
        _, p_all = wilcoxon(diff_all)

        tail = both[(both["true_age"] < CFG["tail_young_max"]) | (both["true_age"] >= CFG["tail_old_min"])]
        diff_tail = tail["abs_err_arm"] - tail["abs_err_base"]
        _, p_tail = wilcoxon(diff_tail) if len(tail) > 5 else (np.nan, np.nan)

        stat_rows.append({
            "comparison": f"{loss_fn} vs smooth_l1",
            "delta_mae_all": float(diff_all.mean()),
            "wilcoxon_p_all": float(p_all),
            "delta_mae_tail": float(diff_tail.mean()),
            "wilcoxon_p_tail": float(p_tail),
        })

    if stat_rows:
        stat_df = pd.DataFrame(stat_rows)
        stat_df.to_csv(out_dir / "statistical_tests.csv", index=False)
        print("\n=== Paired Wilcoxon Tests vs Smooth L1 (seed-averaged patient predictions) ===")
        print(stat_df.to_string(index=False))


def evaluate_retinal_age_gap(
    checkpoint_path: Path,
    splits_dir: Path,
    out_dir: Path,
    device_str: str = "auto",
) -> None:
    """Evaluate a healthy-trained model on diseased OIA-ODIR patients (N==0) for Retinal Age Gap."""
    device = select_device(device_str)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    rc = ckpt["run_config"]

    images_dir = Path(CFG["processed_raw_dir"] if rc["stream"] == "raw" else CFG["processed_clahe_dir"])
    _, eval_tf = build_transforms(CFG["image_size"])

    diseased_csv = splits_dir / "diseased_eval.csv"
    ds = BilateralFundusAgeDataset(
        diseased_csv, images_dir, eval_tf,
        rc["age_mean"], rc["age_std"], rc["min_age"], rc["max_age"], rc["bin_step"],
    )
    loader = DataLoader(ds, batch_size=CFG["batch_size"], shuffle=False, num_workers=CFG["num_workers"])

    model = RETFoundAgeModel(
        weights_path=None,
        head_type=rc["head_type"],
        num_classes=rc["num_classes"],
        proj_dim=CFG["proj_dim"],
        dropout=CFG["dropout"],
        unfreeze_from_block=rc["unfreeze_from_block"],
        model_name=CFG["model_name"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    _, pred_df = evaluate_loader(
        model, loader, device, rc["head_type"],
        rc["age_mean"], rc["age_std"], rc["min_age"], rc["bin_step"],
        min_log_var=rc.get("nll_min_log_var", CFG["nll_min_log_var"]),
        max_log_var=rc.get("nll_max_log_var", CFG["nll_max_log_var"]),
    )

    meta_df = pd.read_csv(diseased_csv)
    merged = meta_df.merge(pred_df, on="ID")
    merged.to_csv(out_dir / "diseased_rag_predictions.csv", index=False)

    # Summarize mean Retinal Age Gap (pred_age - true_age) by OIA-ODIR pathology column
    pathology_names = {
        "D": "Diabetes",
        "G": "Glaucoma",
        "C": "Cataract",
        "A": "AMD",
        "H": "Hypertension",
        "M": "Myopia",
        "O": "Other",
    }
    rag_rows = []
    for col, name in pathology_names.items():
        if col in merged.columns:
            sub = merged[merged[col] == 1]
            rag_rows.append({
                "code": col,
                "pathology": name,
                "n_patients": int(len(sub)),
                "mean_age": float(sub["true_age"].mean()),
                "mean_rag_years": float(sub["age_gap"].mean()),
                "std_rag_years": float(sub["age_gap"].std()),
                "mae_years": float(sub["abs_err"].mean()),
            })
    rag_df = pd.DataFrame(rag_rows)
    rag_df.to_csv(out_dir / "retinal_age_gap_by_pathology.csv", index=False)
    print("\n=== Retinal Age Gap (pred - true) on Diseased OIA-ODIR Patients ===")
    print(rag_df.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and aggregate RETFound biological age runs.")
    parser.add_argument("--runs-dir", type=str, default=CFG["save_dir"])
    parser.add_argument("--splits-dir", type=str, default=CFG["splits_dir"])
    parser.add_argument("--out-dir", type=str, default=CFG["results_dir"])
    parser.add_argument("--rag-checkpoint", type=str, default=None, help="Optional checkpoint for diseased RAG eval.")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    aggregate_runs(Path(args.runs_dir), Path(args.out_dir))
    if args.rag_checkpoint:
        evaluate_retinal_age_gap(Path(args.rag_checkpoint), Path(args.splits_dir), Path(args.out_dir), args.device)
