import json
import argparse
import os
import random
import time
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from config import CFG

from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

import matplotlib.pyplot as plt
from scipy import stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RETFound Age Correction Linear Regression.")
    parser.add_argument("--checkpoints-dir", type=str, default='./checkpoints')
    parser.add_argument("--run-id", required=True, type=str)
    parser.add_argument("--splits-dir", type=str, default=CFG["splits_dir"])
    return parser.parse_args()

def check_residual_curvature(
    df: pd.DataFrame,
    resid_col: str = "age_gap_corr",  # or "age_gap_resid"
    title: str = "Linear-Corrected Residuals vs. True Age",
    save_path: str | None = None,
) -> None:
    age = df["true_age"].to_numpy(dtype=np.float64)
    res = df[resid_col].to_numpy(dtype=np.float64)
    n = len(df)

    # 1. Age-bracket summary + ANOVA / Kruskal-Wallis
    brackets = pd.cut(age, bins=CFG["eval_bins"], labels=CFG["eval_labels"], right=False)
    tmp = pd.DataFrame({"age": age, "res": res, "bracket": brackets})

    summary = tmp.groupby("bracket", observed=False)["res"].agg(
        count="count",
        mean="mean",
        std="std",
    )
    summary["se"] = summary["std"] / np.sqrt(summary["count"])
    summary["ci95"] = 1.96 * summary["se"]
    print("=== Residual Summary by Age Bracket ===")
    print(summary.to_string())

    groups = [g["res"].to_numpy() for _, g in tmp.groupby("bracket", observed=False) if len(g) > 1]
    f_anova, p_anova = stats.f_oneway(*groups)
    h_kw, p_kw = stats.kruskal(*groups)
    print(f"\nOne-way ANOVA across brackets: F = {f_anova:.3f}, p = {p_anova:.4g}")
    print(f"Kruskal-Wallis across brackets: H = {h_kw:.3f}, p = {p_kw:.4g}")

    # 2. Nested F-test: linear vs quadratic (U-shape) and linear vs cubic (S-curve)
    age_c = age - age.mean()
    X1 = np.column_stack([np.ones(n), age_c])
    X2 = np.column_stack([np.ones(n), age_c, age_c**2])
    X3 = np.column_stack([np.ones(n), age_c, age_c**2, age_c**3])

    def rss(X: np.ndarray) -> float:
        coef, _, _, _ = np.linalg.lstsq(X, res, rcond=None)
        return float(np.sum((res - X @ coef) ** 2))

    rss1, rss2, rss3 = rss(X1), rss(X2), rss(X3)

    for label, rss_k, df_add, p_k in [
        ("Quadratic (Y^2)", rss2, 1, 3),
        ("Cubic (Y^2 + Y^3)", rss3, 2, 4),
    ]:
        f_stat = ((rss1 - rss_k) / df_add) / (rss_k / (n - p_k))
        p_val = float(stats.f.sf(f_stat, df_add, n - p_k))
        r2_gain = 1.0 - (rss_k / rss1)
        print(f"Nested F-test [{label} vs Linear]: F = {f_stat:.3f}, p = {p_val:.4g}, ΔR² = {r2_gain:.4f}")

    # 3. Visual diagnostic plot
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.scatter(age, res, alpha=0.35, s=22, label="Patients")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)

    # Smooth quadratic and cubic trend lines
    x_grid = np.linspace(age.min(), age.max(), 200)
    for deg, style, name in [(2, "-", "Quadratic fit"), (3, ":", "Cubic fit")]:
        coeffs = np.polyfit(age, res, deg=deg)
        ax.plot(x_grid, np.polyval(coeffs, x_grid), linestyle=style, linewidth=2, label=name)

    # Bracket means +/- 95% CI at each bracket's mean age
    bracket_x = tmp.groupby("bracket", observed=False)["age"].mean()
    ax.errorbar(
        bracket_x,
        summary["mean"],
        yerr=summary["ci95"],
        fmt="o",
        color="crimson",
        capsize=4,
        linewidth=2,
        label="Bracket mean ± 95% CI",
    )

    ax.set_xlabel("Chronological Age (years)")
    ax.set_ylabel(f"Linear-Corrected Residual ({resid_col})")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


# Usage on your saved test predictions:
# test_df = pd.read_csv("checkpoints/coral_s14/test_age_corrected_predictions.csv")
# check_residual_curvature(test_df, resid_col="age_gap_corr")

def main() -> None:
    args = parse_args()

    run_id = args.run_id
    
    print('Running age correction training for checkpoint: ' + run_id)

    # load from checkpoints
    checkpoint_dir = os.path.join(args.checkpoints_dir, run_id)

    # train linear regression
    val_df = pd.read_csv(os.path.join(checkpoint_dir, "val_predictions.csv"))
    test_df = pd.read_csv(os.path.join(checkpoint_dir, "test_predictions.csv"))

    val_true = val_df["true_age"]
    val_pred = val_df["pred_age"]
    test_true  = test_df["true_age"]
    test_pred = test_df["pred_age"]

    lr = LinearRegression()
    lr.fit(val_true.values.reshape(-1, 1), val_pred)

    alpha = lr.coef_[0]
    beta = lr.intercept_
    print(f"Calibration fit on val (N={len(val_df)}): y_hat = {alpha:.4f} * y + {beta:.4f}")

    filename = 'age_correction.pkl'
    with open(os.path.join(checkpoint_dir, filename), 'wb') as file:
        model = {"alpha": float(alpha), "beta": float(beta)}
        pickle.dump(model, file)

    name = 'Healthy Test'

    test_df["age_gap"] = test_pred - test_true 
    expected_pred = alpha * test_true + beta
    test_df["age_gap_corr"] = test_pred - expected_pred
    test_df["y_corr"] = test_true + test_df["age_gap_corr"]

    r_raw, _ = pearsonr(test_true, test_df["age_gap"])
    r_adj, _ = pearsonr(test_true, test_df["age_gap_corr"])
    print(
        f"{name:18s} | Raw RAG: {test_df['age_gap'].mean():+.2f} (r={r_raw:+.3f}) | Raw MAE: {test_df['age_gap'].abs().mean():+.2f} "
        f"| Adj RAG: {test_df['age_gap_corr'].mean():+.2f} (r={r_adj:+.3f}) | Adj MAE: {test_df['age_gap_corr'].abs().mean():+.2f}"
    )

    test_df.to_csv(os.path.join(checkpoint_dir, "test_age_corrected_predictions.csv"), index=False)

    # open summary.json and add the alpha and beta values for age correction
    summary_path = os.path.join(checkpoint_dir, "summary.json")
    with open(summary_path, "r") as f:
        summary = json.load(f)

    summary["alpha"] = alpha
    summary["beta"] = beta
    summary["raw_rag_metrics"]= {
        "mean": float(test_df["age_gap"].mean()),
        "abs_mean": float(test_df["age_gap"].abs().mean()),
        "std": float(test_df["age_gap"].std()),
        "r": float(r_raw)
    }
    summary["adj_rag_metrics"]= {
        "mean": float(test_df["age_gap_corr"].mean()),
        "abs_mean": float(test_df["age_gap_corr"].abs().mean()),
        "std": float(test_df["age_gap_corr"].std()),
        "r": float(r_adj)
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f , indent=2)

    print("Saved age corrected predictions to: " + os.path.join(checkpoint_dir, "test_age_corrected_predictions.csv"))

    # check_residual_curvature(test_df, resid_col="age_gap_corr", save_path=os.path.join(checkpoint_dir, "age_correction_curvature_plot.png"))

if __name__ == "__main__":
    main()