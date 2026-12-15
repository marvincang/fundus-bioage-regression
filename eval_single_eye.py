"""Zero-retraining single-eye robustness evaluation, inter-eye agreement, and TTA.

Evaluates how well a trained RETFound biological age model generalizes when only
a single eye (left or right) is available, without any retraining:
  1. Bilateral vs. Left-only vs. Right-only vs. Random Single-Eye (Monte Carlo) ablation
  2. Inter-eye consistency: Pearson r, ICC(2,1), mean |L - R|, and Bland-Altman plot
  3. Single-Eye Test-Time Augmentation (TTA): 5 deterministic views (orig, hflip, +/-8 deg,
     hflip + 92% center crop) + TTA uncertainty vs. error correlation
  4. Within-patient unilateral pathology test (paired diseased eye vs. healthy fellow eye
     in the same OIA-ODIR patient)

Usage:
    # Full evaluation (including 5-view Single-Eye TTA):
    python eval_single_eye.py --checkpoint checkpoints/coral_s42/best_model.pth

    # Fast CSV-only analysis (no model forward pass / no TTA):
    python eval_single_eye.py --checkpoint checkpoints/coral_s42/best_model.pth --skip-tta

    # Also run on-the-fly inference on diseased_eval.csv for unilateral pathology analysis:
    python eval_single_eye.py --checkpoint checkpoints/coral_s42/best_model.pth --eval-diseased
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CFG
from src.dataset import BilateralFundusAgeDataset, build_transforms
from src.losses import decode_coral_expected_age
from src.metrics import compute_age_metrics
from src.models import RETFoundAgeModel
from train import evaluate_loader, select_device

PATHOLOGY_MAP = {
    "D": "Diabetes",
    "G": "Glaucoma",
    "C": "Cataract",
    "A": "AMD",
    "H": "Hypertension",
    "M": "Myopia",
    "O": "Other",
}


def compute_icc_2_1(y1: np.ndarray, y2: np.ndarray) -> float:
    """Two-way random effects, absolute agreement, single-rater ICC(2,1)."""
    mat = np.column_stack([y1, y2]).astype(np.float64)
    n, k = mat.shape
    if n < 2:
        return float("nan")
    grand_mean = mat.mean()
    row_means = mat.mean(axis=1)
    col_means = mat.mean(axis=0)

    ms_r = k * np.sum((row_means - grand_mean) ** 2) / (n - 1)
    ms_c = n * np.sum((col_means - grand_mean) ** 2) / (k - 1)
    resid = mat - row_means[:, None] - col_means[None, :] + grand_mean
    ms_e = np.sum(resid ** 2) / ((n - 1) * (k - 1))

    denom = ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e)
    return float((ms_r - ms_e) / denom) if abs(denom) > 1e-12 else float("nan")


def decode_single_eye_output(
    out: torch.Tensor,
    head_type: str,
    age_mean: float,
    age_std: float,
    min_age: int,
    bin_step: int,
) -> torch.Tensor:
    """Decode raw model output for a batch of single-eye images into predicted years."""
    if head_type == "coral":
        return decode_coral_expected_age(out.float(), min_age=min_age, bin_step=bin_step)
    if head_type == "heteroscedastic":
        return out[:, 0].float() * age_std + age_mean
    return out.float() * age_std + age_mean


def build_tta_views(x: torch.Tensor) -> List[torch.Tensor]:
    """Generate 5 deterministic TTA views from a normalized batch tensor (B, C, H, W)."""
    _, _, h, w = x.shape
    crop_h, crop_w = int(round(h * 0.92)), int(round(w * 0.92))
    top = (h - crop_h) // 2
    left = (w - crop_w) // 2

    x_flip = TF.hflip(x)
    x_rot_p = TF.rotate(x, angle=8.0)
    x_rot_m = TF.rotate(x, angle=-8.0)
    x_flip_crop = TF.resized_crop(x_flip, top=top, left=left, height=crop_h, width=crop_w, size=[h, w])
    return [x, x_flip, x_rot_p, x_rot_m, x_flip_crop]


@torch.no_grad()
def evaluate_loader_with_tta(
    model: RETFoundAgeModel,
    loader: DataLoader,
    device: torch.device,
    head_type: str,
    age_mean: float,
    age_std: float,
    min_age: int,
    bin_step: int,
) -> pd.DataFrame:
    """Run raw + 5-view TTA single-eye inference for both eyes of every patient."""
    model.eval()
    device_type = device.type
    use_amp = device_type in {"cuda", "mps"}
    amp_dtype = torch.float16 if device_type == "cuda" else torch.bfloat16

    rows: List[Dict] = []

    for batch in tqdm(loader, desc="Single-Eye TTA Eval", leave=False):
        left_img = batch["left_img"].to(device, non_blocking=True)
        right_img = batch["right_img"].to(device, non_blocking=True)
        raw_age = batch["raw_age"].numpy()
        pids = batch["patient_id"].numpy()

        left_views = build_tta_views(left_img)
        right_views = build_tta_views(right_img)

        l_preds_views, r_preds_views = [], []
        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
            for lv, rv in zip(left_views, right_views):
                pl = decode_single_eye_output(model(lv), head_type, age_mean, age_std, min_age, bin_step)
                pr = decode_single_eye_output(model(rv), head_type, age_mean, age_std, min_age, bin_step)
                l_preds_views.append(pl.detach().cpu().numpy())
                r_preds_views.append(pr.detach().cpu().numpy())

        # Shape: (n_views, B)
        l_stack = np.stack(l_preds_views, axis=0)
        r_stack = np.stack(r_preds_views, axis=0)

        l_raw = l_stack[0]
        r_raw = r_stack[0]
        l_flip_avg = 0.5 * (l_stack[0] + l_stack[1])
        r_flip_avg = 0.5 * (r_stack[0] + r_stack[1])
        l_tta = l_stack.mean(axis=0)
        r_tta = r_stack.mean(axis=0)
        l_tta_std = l_stack.std(axis=0, ddof=1)
        r_tta_std = r_stack.std(axis=0, ddof=1)

        for i in range(len(pids)):
            rows.append({
                "ID": int(pids[i]),
                "true_age": float(raw_age[i]),
                "pred_left": float(l_raw[i]),
                "pred_right": float(r_raw[i]),
                "pred_age": float(0.5 * (l_raw[i] + r_raw[i])),
                "pred_left_flip": float(l_flip_avg[i]),
                "pred_right_flip": float(r_flip_avg[i]),
                "pred_left_tta": float(l_tta[i]),
                "pred_right_tta": float(r_tta[i]),
                "pred_age_tta": float(0.5 * (l_tta[i] + r_tta[i])),
                "tta_std_left": float(l_tta_std[i]),
                "tta_std_right": float(r_tta_std[i]),
            })

    return pd.DataFrame(rows)


def summarize_mode(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    m = compute_age_metrics(y_true, y_pred)
    return {
        "mode": name,
        "mae": m["mae"],
        "rmse": m["rmse"],
        "tail_mae": m["tail_mae"],
        "mae_lt40": m["mae_lt40"],
        "mae_ge70": m["mae_ge70"],
        "cal_slope": m["cal_slope"],
        "pearson_r": m["pearson_r"],
        "r2": m["r2"],
    }


def simulate_random_single_eye(
    y_true: np.ndarray,
    pred_l: np.ndarray,
    pred_r: np.ndarray,
    n_mc: int = 1000,
    seed: int = 42,
) -> Dict:
    """Monte Carlo simulation: randomly observe only 1 eye per patient."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = ["mae", "rmse", "tail_mae", "mae_lt40", "mae_ge70", "cal_slope", "pearson_r", "r2"]
    accum = {k: [] for k in keys}

    for _ in range(n_mc):
        pick_left = rng.integers(0, 2, size=n, dtype=bool)
        y_pred = np.where(pick_left, pred_l, pred_r)
        m = compute_age_metrics(y_true, y_pred)
        for k in keys:
            accum[k].append(m[k])

    row = {"mode": f"Random Single Eye ({n_mc}x MC mean)"}
    for k in keys:
        row[k] = float(np.mean(accum[k]))
    row["mae_mc_std"] = float(np.std(accum["mae"], ddof=1))
    return row


def run_ablation_and_agreement(
    pred_df: pd.DataFrame,
    run_id: str,
    out_dir: Path,
    n_mc: int = 1000,
) -> Tuple[pd.DataFrame, Dict]:
    y_true = pred_df["true_age"].to_numpy(dtype=np.float64)
    p_l = pred_df["pred_left"].to_numpy(dtype=np.float64)
    p_r = pred_df["pred_right"].to_numpy(dtype=np.float64)
    p_bi = pred_df["pred_age"].to_numpy(dtype=np.float64)

    rows = [
        summarize_mode("Bilateral (L+R)", y_true, p_bi),
        summarize_mode("Left Eye Only", y_true, p_l),
        summarize_mode("Right Eye Only", y_true, p_r),
        simulate_random_single_eye(y_true, p_l, p_r, n_mc=n_mc),
    ]

    has_tta = "pred_left_tta" in pred_df.columns
    if has_tta:
        p_lf = pred_df["pred_left_flip"].to_numpy(dtype=np.float64)
        p_rf = pred_df["pred_right_flip"].to_numpy(dtype=np.float64)
        p_lt = pred_df["pred_left_tta"].to_numpy(dtype=np.float64)
        p_rt = pred_df["pred_right_tta"].to_numpy(dtype=np.float64)
        p_bt = pred_df["pred_age_tta"].to_numpy(dtype=np.float64)

        rows.append(summarize_mode("Left Eye + Flip TTA (2x)", y_true, p_lf))
        rows.append(summarize_mode("Right Eye + Flip TTA (2x)", y_true, p_rf))
        rows.append(summarize_mode("Left Eye + 5x TTA", y_true, p_lt))
        rows.append(summarize_mode("Right Eye + 5x TTA", y_true, p_rt))
        mc_tta = simulate_random_single_eye(y_true, p_lt, p_rt, n_mc=n_mc)
        mc_tta["mode"] = f"Random Single Eye + 5x TTA ({n_mc}x MC mean)"
        rows.append(mc_tta)
        rows.append(summarize_mode("Bilateral + 5x TTA", y_true, p_bt))

    ablation_df = pd.DataFrame(rows)
    ablation_path = out_dir / f"single_eye_ablation_{run_id}.csv"
    ablation_df.to_csv(ablation_path, index=False)

    # Inter-eye consistency & paired tests
    diff_lr = p_l - p_r
    abs_diff_lr = np.abs(diff_lr)
    r_lr, p_r_lr = pearsonr(p_l, p_r)
    icc_lr = compute_icc_2_1(p_l, p_r)
    _, p_bias_t = ttest_rel(p_l, p_r)
    _, p_err_lr = wilcoxon(np.abs(p_l - y_true) - np.abs(p_r - y_true))
    _, p_bi_vs_l = wilcoxon(np.abs(p_bi - y_true) - np.abs(p_l - y_true))
    _, p_bi_vs_r = wilcoxon(np.abs(p_bi - y_true) - np.abs(p_r - y_true))

    agreement = {
        "run_id": run_id,
        "n_patients": int(len(pred_df)),
        "mean_signed_diff_L_minus_R": float(np.mean(diff_lr)),
        "std_diff_L_minus_R": float(np.std(diff_lr, ddof=1)),
        "bland_altman_loa_low": float(np.mean(diff_lr) - 1.96 * np.std(diff_lr, ddof=1)),
        "bland_altman_loa_high": float(np.mean(diff_lr) + 1.96 * np.std(diff_lr, ddof=1)),
        "mean_abs_inter_eye_diff": float(np.mean(abs_diff_lr)),
        "median_abs_inter_eye_diff": float(np.median(abs_diff_lr)),
        "inter_eye_pearson_r": float(r_lr),
        "inter_eye_pearson_p": float(p_r_lr),
        "inter_eye_icc_2_1": float(icc_lr),
        "laterality_bias_ttest_p": float(p_bias_t),
        "wilcoxon_p_left_vs_right_abs_err": float(p_err_lr),
        "wilcoxon_p_bilateral_vs_left_abs_err": float(p_bi_vs_l),
        "wilcoxon_p_bilateral_vs_right_abs_err": float(p_bi_vs_r),
    }

    if has_tta:
        _, p_l_tta = wilcoxon(np.abs(p_lt - y_true) - np.abs(p_l - y_true))
        _, p_r_tta = wilcoxon(np.abs(p_rt - y_true) - np.abs(p_r - y_true))
        all_tta_std = np.concatenate([pred_df["tta_std_left"].to_numpy(), pred_df["tta_std_right"].to_numpy()])
        all_abs_err = np.concatenate([np.abs(p_lt - y_true), np.abs(p_rt - y_true)])
        rho_unc, p_unc = spearmanr(all_tta_std, all_abs_err)

        agreement["wilcoxon_p_left_tta_vs_raw"] = float(p_l_tta)
        agreement["wilcoxon_p_right_tta_vs_raw"] = float(p_r_tta)
        agreement["inter_eye_icc_2_1_tta"] = float(compute_icc_2_1(p_lt, p_rt))
        agreement["mean_abs_inter_eye_diff_tta"] = float(np.mean(np.abs(p_lt - p_rt)))
        agreement["tta_std_vs_abs_err_spearman_rho"] = float(rho_unc)
        agreement["tta_std_vs_abs_err_spearman_p"] = float(p_unc)

    agree_path = out_dir / f"inter_eye_agreement_{run_id}.json"
    with open(agree_path, "w") as f:
        json.dump(agreement, f, indent=2)

    # Bland-Altman + scatter plot
    plot_path = out_dir / f"inter_eye_bland_altman_{run_id}.png"
    _save_inter_eye_plot(p_l, p_r, agreement, plot_path)

    print(f"\n=== Single-Eye Robustness Ablation ({run_id}) -> {ablation_path} ===")
    print(ablation_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\n=== Inter-Eye Agreement ({run_id}) -> {agree_path} ===")
    print(
        f"N={agreement['n_patients']} | Inter-eye r={agreement['inter_eye_pearson_r']:.3f} | "
        f"ICC(2,1)={agreement['inter_eye_icc_2_1']:.3f} | "
        f"Mean |L-R|={agreement['mean_abs_inter_eye_diff']:.2f} yrs | "
        f"Bias (L-R)={agreement['mean_signed_diff_L_minus_R']:+.2f} yrs (p={agreement['laterality_bias_ttest_p']:.3g})"
    )
    print(
        f"Paired Wilcoxon (abs err): L vs R p={agreement['wilcoxon_p_left_vs_right_abs_err']:.3g} | "
        f"Bi vs L p={agreement['wilcoxon_p_bilateral_vs_left_abs_err']:.3g} | "
        f"Bi vs R p={agreement['wilcoxon_p_bilateral_vs_right_abs_err']:.3g}"
    )
    if has_tta:
        print(
            f"TTA vs Raw (abs err): Left p={agreement['wilcoxon_p_left_tta_vs_raw']:.3g}, "
            f"Right p={agreement['wilcoxon_p_right_tta_vs_raw']:.3g} | "
            f"TTA ICC(2,1)={agreement['inter_eye_icc_2_1_tta']:.3f} | "
            f"Uncertainty Spearman rho={agreement['tta_std_vs_abs_err_spearman_rho']:+.3f} "
            f"(p={agreement['tta_std_vs_abs_err_spearman_p']:.3g})"
        )
    print(f"Saved inter-eye plot to: {plot_path}")

    return ablation_df, agreement


def _save_inter_eye_plot(
    p_l: np.ndarray,
    p_r: np.ndarray,
    agreement: Dict,
    save_path: Path,
) -> None:
    mean_lr = 0.5 * (p_l + p_r)
    diff_lr = p_l - p_r
    bias = agreement["mean_signed_diff_L_minus_R"]
    loa_lo = agreement["bland_altman_loa_low"]
    loa_hi = agreement["bland_altman_loa_high"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: scatter L vs R
    ax = axes[0]
    ax.scatter(p_l, p_r, alpha=0.45, s=22)
    lo = min(p_l.min(), p_r.min()) - 2
    hi = max(p_l.max(), p_r.max()) + 2
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="Identity (L = R)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Left Eye Predicted Age (years)")
    ax.set_ylabel("Right Eye Predicted Age (years)")
    ax.set_title(
        f"Inter-Eye Consistency\nr = {agreement['inter_eye_pearson_r']:.3f}, "
        f"ICC(2,1) = {agreement['inter_eye_icc_2_1']:.3f}"
    )
    ax.legend()

    # Right: Bland-Altman
    ax = axes[1]
    ax.scatter(mean_lr, diff_lr, alpha=0.45, s=22)
    ax.axhline(bias, color="crimson", linestyle="-", linewidth=1.5, label=f"Mean bias: {bias:+.2f} yr")
    ax.axhline(loa_hi, color="gray", linestyle="--", linewidth=1, label=f"+1.96 SD: {loa_hi:+.2f} yr")
    ax.axhline(loa_lo, color="gray", linestyle="--", linewidth=1, label=f"-1.96 SD: {loa_lo:+.2f} yr")
    ax.axhline(0.0, color="black", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Bilateral Mean Predicted Age (years)")
    ax.set_ylabel("Left - Right Predicted Age (years)")
    ax.set_title(f"Bland-Altman (Mean |L-R| = {agreement['mean_abs_inter_eye_diff']:.2f} yrs)")
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def run_unilateral_pathology_analysis(
    diseased_merged: pd.DataFrame,
    run_id: str,
    out_dir: Path,
) -> pd.DataFrame:
    """Paired within-patient test: diseased eye vs. healthy fellow eye in the same person."""
    l_kw = diseased_merged["Left-Diagnostic Keywords"].fillna("").str.strip().str.lower()
    r_kw = diseased_merged["Right-Diagnostic Keywords"].fillna("").str.strip().str.lower()

    l_normal = l_kw == "normal fundus"
    r_normal = r_kw == "normal fundus"

    unilateral = diseased_merged[l_normal ^ r_normal].copy()
    if unilateral.empty:
        print("No strictly unilateral patients found in diseased_eval.")
        return pd.DataFrame()

    # Assign diseased vs healthy fellow eye prediction per patient
    left_is_healthy = l_normal.loc[unilateral.index].to_numpy()
    unilateral["pred_healthy_eye"] = np.where(left_is_healthy, unilateral["pred_left"], unilateral["pred_right"])
    unilateral["pred_diseased_eye"] = np.where(left_is_healthy, unilateral["pred_right"], unilateral["pred_left"])
    unilateral["within_patient_delta"] = unilateral["pred_diseased_eye"] - unilateral["pred_healthy_eye"]

    rows: List[Dict] = []

    def _summarize(label: str, sub: pd.DataFrame) -> Dict:
        delta = sub["within_patient_delta"].to_numpy(dtype=np.float64)
        _, p_w = wilcoxon(delta) if len(sub) >= 6 else (np.nan, np.nan)
        return {
            "cohort": label,
            "n_unilateral_patients": int(len(sub)),
            "mean_age": float(sub["true_age"].mean()),
            "mean_pred_healthy_eye": float(sub["pred_healthy_eye"].mean()),
            "mean_pred_diseased_eye": float(sub["pred_diseased_eye"].mean()),
            "mean_delta_diseased_minus_healthy": float(np.mean(delta)),
            "median_delta": float(np.median(delta)),
            "std_delta": float(np.std(delta, ddof=1)) if len(sub) > 1 else 0.0,
            "wilcoxon_p": float(p_w),
        }

    rows.append(_summarize("All Unilateral Patients", unilateral))
    for code, name in PATHOLOGY_MAP.items():
        if code in unilateral.columns:
            sub = unilateral[unilateral[code] == 1]
            if len(sub) >= 5:
                rows.append(_summarize(f"{code} - {name}", sub))

    out_df = pd.DataFrame(rows)
    out_path = out_dir / f"unilateral_pathology_{run_id}.csv"
    out_df.to_csv(out_path, index=False)

    print(f"\n=== Within-Patient Unilateral Pathology (Diseased Eye - Healthy Fellow Eye) -> {out_path} ===")
    print(out_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return out_df


def load_model_from_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[RETFoundAgeModel, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    rc = ckpt["run_config"]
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
    return model, rc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-retraining single-eye robustness evaluation and TTA.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(Path(CFG["save_dir"]) / "coral_s42" / "best_model.pth"),
        help="Path to best_model.pth checkpoint.",
    )
    parser.add_argument("--splits-dir", type=str, default=CFG["splits_dir"])
    parser.add_argument("--out-dir", type=str, default=CFG["results_dir"])
    parser.add_argument(
        "--skip-tta",
        action="store_true",
        help="Skip GPU/CPU TTA inference and run instant ablation + inter-eye agreement from saved test_predictions.csv.",
    )
    parser.add_argument(
        "--eval-diseased",
        action="store_true",
        help="Run model inference on diseased_eval.csv if cached predictions are not found.",
    )
    parser.add_argument("--n-mc", type=int, default=1000, help="Monte Carlo draws for random single-eye simulation.")
    parser.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    parser.add_argument("--num-workers", type=int, default=CFG["num_workers"])
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    ckpt_dir = ckpt_path.parent
    run_id = ckpt_dir.name
    splits_dir = Path(args.splits_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, rc = None, None
    device = select_device(args.device)

    if args.skip_tta:
        saved_test_csv = ckpt_dir / "test_predictions.csv"
        if not saved_test_csv.is_file():
            raise FileNotFoundError(f"Saved test predictions not found at {saved_test_csv}. Remove --skip-tta to run inference.")
        pred_df = pd.read_csv(saved_test_csv)
    else:
        model, rc = load_model_from_checkpoint(ckpt_path, device)
        run_id = rc["run_id"]
        images_dir = Path(CFG["processed_raw_dir"] if rc["stream"] == "raw" else CFG["processed_clahe_dir"])
        _, eval_tf = build_transforms(CFG["image_size"])
        test_ds = BilateralFundusAgeDataset(
            splits_dir / "test.csv",
            images_dir,
            eval_tf,
            rc["age_mean"],
            rc["age_std"],
            rc["min_age"],
            rc["max_age"],
            rc["bin_step"],
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        pred_df = evaluate_loader_with_tta(
            model,
            test_loader,
            device,
            rc["head_type"],
            rc["age_mean"],
            rc["age_std"],
            rc["min_age"],
            rc["bin_step"],
        )
        tta_out = out_dir / f"test_single_eye_tta_{run_id}.csv"
        pred_df.to_csv(tta_out, index=False)
        print(f"Saved single-eye + TTA predictions to: {tta_out}")

    run_ablation_and_agreement(pred_df, run_id=run_id, out_dir=out_dir, n_mc=args.n_mc)

    # Optional within-patient unilateral pathology analysis
    cached_diseased = out_dir / f"diseased_patient_predictions_{run_id}.csv"
    if cached_diseased.is_file():
        diseased_merged = pd.read_csv(cached_diseased)
        run_unilateral_pathology_analysis(diseased_merged, run_id=run_id, out_dir=out_dir)
    elif args.eval_diseased:
        if model is None or rc is None:
            model, rc = load_model_from_checkpoint(ckpt_path, device)
        images_dir = Path(CFG["processed_raw_dir"] if rc["stream"] == "raw" else CFG["processed_clahe_dir"])
        _, eval_tf = build_transforms(CFG["image_size"])
        diseased_csv = splits_dir / "diseased_eval.csv"
        ds = BilateralFundusAgeDataset(
            diseased_csv,
            images_dir,
            eval_tf,
            rc["age_mean"],
            rc["age_std"],
            rc["min_age"],
            rc["max_age"],
            rc["bin_step"],
        )
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        _, dis_pred = evaluate_loader(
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
        diseased_merged = pd.read_csv(diseased_csv).merge(dis_pred, on="ID")
        run_unilateral_pathology_analysis(diseased_merged, run_id=run_id, out_dir=out_dir)


if __name__ == "__main__":
    main()
