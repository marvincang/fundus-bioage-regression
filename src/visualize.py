"""Publication-grade IEEE figures for CSC 8260 final report & presentation.

Generates 300 DPI figures in ./results/figures/:
  1. convergence_curves.png     - Train vs. Val MAE across epochs (overfitting dynamics)
  2. calibration_scatter.png    - Predicted vs. True Age with calibration slope alpha
  3. bracket_mae_comparison.png - Per-age-bracket MAE grouped bar chart (<40 .. 70+)
  4. retinal_age_gap.png        - Retinal Age Gap across OIA-ODIR pathologies (if available)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import CFG


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
        return plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for generating plots. Install it with: pip install matplotlib"
        ) from exc


LOSS_LABELS = {
    "smooth_l1": "Smooth L1",
    "weighted_smooth_l1": "Freq-Weighted Smooth L1",
    "coral": "Standard CORAL",
    "focal_coral": "Focal-CORAL",
    "focal_r": "Focal-R",
    "beta_nll": "Heteroscedastic Gaussian NLL",
}
LOSS_COLORS = {
    "smooth_l1": "#1f77b4",
    "weighted_smooth_l1": "#2ca02c",
    "coral": "#d62728",
    "focal_coral": "#9467bd",
    "focal_r": "#8c564b",
    "beta_nll": "#ff7f0e",
}


def plot_convergence_curves(logs_dir: Path, out_dir: Path, seed: int = 42) -> None:
    plt = _require_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=300)

    plotted = False
    for loss_fn, label in LOSS_LABELS.items():
        hist_path = logs_dir / f"{loss_fn}_s{seed}" / "history.csv"
        if not hist_path.is_file():
            hist_path = logs_dir / f"{loss_fn}_raw_s{seed}" / "history.csv"
        if not hist_path.is_file():
            continue
        df = pd.read_csv(hist_path)
        c = LOSS_COLORS[loss_fn]
        axes[0].plot(df["epoch"], df["train_mae"], label=label, color=c, linewidth=1.8)
        axes[1].plot(df["epoch"], df["val_mae"], label=label, color=c, linewidth=1.8)
        plotted = True

    if not plotted:
        plt.close(fig)
        return

    axes[0].set_title("Training MAE Across Epochs")
    axes[1].set_title("Validation MAE Across Epochs (Patient-Level)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MAE (years)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "convergence_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_scatter(runs_dir: Path, out_dir: Path, seed: int = 42) -> None:
    plt = _require_matplotlib()
    available = []
    for loss_fn in LOSS_LABELS:
        p = runs_dir / f"{loss_fn}_s{seed}" / "test_predictions.csv"
        if not p.is_file():
            p = runs_dir / f"{loss_fn}_raw_s{seed}" / "test_predictions.csv"
        if p.is_file():
            available.append((loss_fn, p))

    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(3.6 * len(available), 3.4), dpi=300, sharey=True)
    if len(available) == 1:
        axes = [axes]

    for ax, (loss_fn, pred_path) in zip(axes, available):
        df = pd.read_csv(pred_path)
        y = df["true_age"].to_numpy()
        yhat = df["pred_age"].to_numpy()
        slope, intercept = np.polyfit(y, yhat, deg=1)
        mae = np.mean(np.abs(yhat - y))

        ax.scatter(y, yhat, alpha=0.55, s=18, color=LOSS_COLORS[loss_fn], edgecolors="none")
        xs = np.linspace(18, 90, 100)
        ax.plot(xs, xs, "k--", linewidth=1.0, alpha=0.6, label="Identity (y=x)")
        ax.plot(xs, slope * xs + intercept, color="#222222", linewidth=1.6, label=f"Fit (α={slope:.2f})")
        ax.set_title(f"{LOSS_LABELS[loss_fn]}\nMAE={mae:.2f} yrs, α={slope:.2f}", fontsize=9)
        ax.set_xlabel("Chronological Age (yrs)")
        ax.set_xlim(18, 90)
        ax.set_ylim(18, 90)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(frameon=False, fontsize=7, loc="upper left")

    axes[0].set_ylabel("Predicted Retinal Age (yrs)")
    fig.tight_layout()
    fig.savefig(out_dir / "calibration_scatter.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_bracket_mae(results_dir: Path, out_dir: Path) -> None:
    plt = _require_matplotlib()
    per_run_path = results_dir / "per_run_results.csv"
    if not per_run_path.is_file():
        return

    df = pd.read_csv(per_run_path)
    df = df[df["stream"] == "raw"]
    if df.empty:
        return

    brackets = CFG["eval_labels"]
    x = np.arange(len(brackets))
    present_losses = [l for l in LOSS_LABELS if l in set(df["loss_fn"])]
    width = 0.8 / max(1, len(present_losses))

    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=300)
    for i, loss_fn in enumerate(present_losses):
        sub = df[df["loss_fn"] == loss_fn]
        means = [sub[f"test_mae_{b}"].mean() for b in brackets]
        stds = [sub[f"test_mae_{b}"].std(ddof=1) if len(sub) > 1 else 0.0 for b in brackets]
        ax.bar(
            x + (i - (len(present_losses) - 1) / 2) * width,
            means,
            width=width,
            yerr=stds,
            capsize=2.5,
            label=LOSS_LABELS[loss_fn],
            color=LOSS_COLORS[loss_fn],
            alpha=0.88,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(brackets)
    ax.set_xlabel("Age Bracket (years)")
    ax.set_ylabel("Test MAE (years)")
    ax.set_title("Stratified Test MAE by Age Bracket (Mean ± Std Across Seeds)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "bracket_mae_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CSC 8260 figures.")
    parser.add_argument("--logs-dir", type=str, default=CFG["logs_dir"])
    parser.add_argument("--runs-dir", type=str, default=CFG["save_dir"])
    parser.add_argument("--results-dir", type=str, default=CFG["results_dir"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fig_dir = Path(args.results_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_convergence_curves(Path(args.logs_dir), fig_dir, seed=args.seed)
    plot_calibration_scatter(Path(args.runs_dir), fig_dir, seed=args.seed)
    plot_bracket_mae(Path(args.results_dir), fig_dir)
    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
