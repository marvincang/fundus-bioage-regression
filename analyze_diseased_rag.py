"""3-Seed Ensemble Retinal Age Gap (RAG) Analysis on Diseased OIA-ODIR Cohorts.

Performs a complete, Trofimova et al. (2026)-aligned diseased cohort RAG analysis:
  1. Loads (or generates & caches) predictions for each seed in --run-ids and computes
     3-seed ensemble predictions (pred_left, pred_right, pred_age) per patient ID.
  2. Fits linear age-bias calibration (pred_age = alpha * true_age + beta) strictly on
     the 3-seed ensemble HEALTHY validation set, and applies it to healthy test and
     diseased cohorts (supports --correction residual [default] or cole).
  3. Per-pathology vs. healthy control analysis (D, G, C, A, H, M, O), both overall
     and isolated (single-pathology):
       - Raw & corrected mean RAG (95% CI), Cohen's d, Mann-Whitney U
       - Age + age^2 + sex adjusted OLS mean difference (delta RAG in years)
       - Age + age^2 + sex adjusted Logistic Regression Odds Ratios per 1-SD RAG
       - Benjamini-Hochberg FDR correction across pathologies
  4. Comorbidity dose-response analysis: 0 (Healthy) vs. 1 vs. 2+ pathologies
  5. Within-patient unilateral pathology test (diseased eye vs. healthy fellow eye)
  6. Sex & age-strata (<55 vs >=55) comparison
  7. Exports clean CSV tables + 3 publication-ready figures into results/diseased_rag_<tag>/.

Usage:
    # Default 3-seed CORAL ensemble (auto-runs missing diseased_eval inference and caches it):
    python analyze_diseased_rag.py

    # Custom seeds / loss arm or Cole correction:
    python analyze_diseased_rag.py --run-ids coral_s14 coral_s25 coral_s42 --correction residual
    python analyze_diseased_rag.py --run-ids coral_s14 coral_s25 coral_s42 --correction cole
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
from scipy import stats
from scipy.stats import false_discovery_control, mannwhitneyu, pearsonr, spearmanr, ttest_ind, wilcoxon
from sklearn.linear_model import LinearRegression

from config import CFG
from eval_cohorts import run_split
from src.metrics import compute_age_metrics
from src.models import RETFoundAgeModel
from train import select_device

PATHOLOGY_MAP = {
    "D": "Diabetes",
    "G": "Glaucoma",
    "C": "Cataract",
    "A": "AMD",
    "H": "Hypertension",
    "M": "Myopia",
    "O": "Other",
}
PATHOLOGY_COLS = list(PATHOLOGY_MAP.keys())


# ---------------------------------------------------------------------------
# Data loading & 3-seed ensemble helpers
# ---------------------------------------------------------------------------

def _load_or_run_diseased(
    run_id: str,
    checkpoints_dir: Path,
    splits_dir: Path,
    results_dir: Path,
    batch_size: int,
    num_workers: int,
    device_str: str,
) -> pd.DataFrame:
    cached = results_dir / f"diseased_patient_predictions_{run_id}.csv"
    if cached.is_file():
        return pd.read_csv(cached)

    ckpt_path = checkpoints_dir / run_id / "best_model.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Missing both cached diseased predictions ({cached}) and checkpoint ({ckpt_path})."
        )

    print(f"[{run_id}] Cached diseased predictions not found; running inference on diseased_eval.csv...")
    device = select_device(device_str)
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

    merged = run_split(
        model, rc, splits_dir / "diseased_eval.csv", images_dir, device, batch_size, num_workers
    )
    merged.to_csv(cached, index=False)
    print(f"[{run_id}] Cached diseased predictions to {cached}")
    return merged


def _load_test_predictions(
    run_id: str,
    checkpoints_dir: Path,
    splits_dir: Path,
    results_dir: Path,
) -> pd.DataFrame:
    cached = results_dir / f"test_patient_predictions_{run_id}.csv"
    if cached.is_file():
        return pd.read_csv(cached)
    pred_path = checkpoints_dir / run_id / "test_predictions.csv"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Test predictions not found at {pred_path}")
    meta = pd.read_csv(splits_dir / "test.csv")
    preds = pd.read_csv(pred_path)
    return meta.merge(preds, on="ID")


def build_seed_ensemble(
    dfs: List[pd.DataFrame],
    meta_cols: List[str],
) -> Tuple[pd.DataFrame, float]:
    """Average pred_left, pred_right, pred_age across seeds per patient ID."""
    pred_cols = ["pred_left", "pred_right", "pred_age"]
    stacked = pd.concat([df[["ID", "true_age"] + pred_cols] for df in dfs], ignore_index=True)

    mean_df = stacked.groupby("ID", as_index=False)[["true_age"] + pred_cols].mean()
    if len(dfs) > 1:
        sd_df = stacked.groupby("ID", as_index=False)["pred_age"].std(ddof=1)
        mean_inter_seed_sd = float(sd_df["pred_age"].mean())
    else:
        mean_inter_seed_sd = 0.0

    # Attach metadata from first seed dataframe
    keep_meta = [c for c in meta_cols if c in dfs[0].columns and c not in mean_df.columns]
    meta = dfs[0][["ID"] + keep_meta].drop_duplicates(subset=["ID"])
    ens = meta.merge(mean_df, on="ID")
    ens["age_gap_raw"] = ens["pred_age"] - ens["true_age"]
    ens["abs_err_raw"] = ens["age_gap_raw"].abs()
    return ens, mean_inter_seed_sd


# ---------------------------------------------------------------------------
# Exact OLS & Logistic Regression helpers (zero extra dependencies)
# ---------------------------------------------------------------------------

def fit_ols(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (beta, se, t_vals, p_vals) for OLS with design matrix X."""
    n, p = X.shape
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(np.sum(resid ** 2)) / max(1, n - p)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=max(1, n - p))
    return beta, se, t_vals, p_vals


def fit_logistic_mle(
    X: np.ndarray,
    y: np.ndarray,
    max_iter: int = 50,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unregularized binary logistic regression via IRLS; returns (beta, se, z_vals, p_vals)."""
    n, p = X.shape
    beta = np.zeros(p, dtype=np.float64)
    # Initialize intercept to log-odds of positive prevalence
    p_bar = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    beta[0] = np.log(p_bar / (1.0 - p_bar))

    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(prob * (1.0 - prob), 1e-9)
        grad = X.T @ (y - prob)
        hess = (X.T * w) @ X
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess + 1e-6 * np.eye(p), grad, rcond=None)[0]
        beta_new = beta + step
        if np.max(np.abs(step)) < tol:
            beta = beta_new
            break
        beta = beta_new

    eta = np.clip(X @ beta, -30.0, 30.0)
    prob = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(prob * (1.0 - prob), 1e-9)
    fisher = (X.T * w) @ X
    cov = np.linalg.pinv(fisher)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    z_vals = beta / se
    p_vals = 2.0 * stats.norm.sf(np.abs(z_vals))
    return beta, se, z_vals, p_vals


def cohens_d(x1: np.ndarray, x0: np.ndarray) -> float:
    n1, n0 = len(x1), len(x0)
    if n1 < 2 or n0 < 2:
        return float("nan")
    s1 = np.var(x1, ddof=1)
    s0 = np.var(x0, ddof=1)
    sp = np.sqrt(((n1 - 1) * s1 + (n0 - 1) * s0) / (n1 + n0 - 2))
    return float((np.mean(x1) - np.mean(x0)) / sp) if sp > 1e-12 else float("nan")


# ---------------------------------------------------------------------------
# Core analyses
# ---------------------------------------------------------------------------

def apply_calibration(
    df: pd.DataFrame,
    alpha: float,
    beta: float,
    method: str,
) -> pd.DataFrame:
    out = df.copy()
    y_true = out["true_age"].to_numpy(dtype=np.float64)
    y_pred = out["pred_age"].to_numpy(dtype=np.float64)

    if method == "cole":
        out["y_corr"] = (y_pred - beta) / alpha
        out["age_gap_corr"] = out["y_corr"] - y_true
    else:  # residual (Beheshti / Smith)
        out["age_gap_corr"] = y_pred - (alpha * y_true + beta)
        out["y_corr"] = y_true + out["age_gap_corr"]
    return out


def analyze_pathologies(
    healthy_df: pd.DataFrame,
    diseased_df: pd.DataFrame,
    isolated_only: bool = False,
) -> pd.DataFrame:
    """Compare each pathology vs. healthy test controls with unadjusted + adjusted tests."""
    h_rag = healthy_df["age_gap_corr"].to_numpy(dtype=np.float64)
    rows: List[Dict] = []

    for code, name in PATHOLOGY_MAP.items():
        if code not in diseased_df.columns:
            continue
        if isolated_only:
            sub = diseased_df[(diseased_df[code] == 1) & (diseased_df["n_diseases"] == 1)]
        else:
            sub = diseased_df[diseased_df[code] == 1]

        if len(sub) < 10:
            continue

        d_rag = sub["age_gap_corr"].to_numpy(dtype=np.float64)
        d_raw = sub["age_gap_raw"].to_numpy(dtype=np.float64)

        _, p_mwu = mannwhitneyu(d_rag, h_rag, alternative="two-sided")
        d_eff = cohens_d(d_rag, h_rag)

        # Combine healthy (0) + pathology (1) for covariate-adjusted regressions
        comb = pd.concat(
            [
                healthy_df[["true_age", "Patient Sex", "age_gap_corr", "z_rag"]].assign(is_case=0),
                sub[["true_age", "Patient Sex", "age_gap_corr", "z_rag"]].assign(is_case=1),
            ],
            ignore_index=True,
        )
        age_dec = (comb["true_age"].to_numpy(dtype=np.float64) - comb["true_age"].mean()) / 10.0
        is_male = (comb["Patient Sex"].fillna("").str.strip().str.lower() == "male").to_numpy(dtype=np.float64)
        is_case = comb["is_case"].to_numpy(dtype=np.float64)
        rag_y = comb["age_gap_corr"].to_numpy(dtype=np.float64)
        z_rag = comb["z_rag"].to_numpy(dtype=np.float64)

        # OLS: RAG_corr ~ 1 + is_case + age_dec + age_dec^2 + is_male
        X_ols = np.column_stack([np.ones(len(comb)), is_case, age_dec, age_dec ** 2, is_male])
        b_ols, se_ols, _, p_ols = fit_ols(X_ols, rag_y)

        # Logistic: is_case ~ 1 + z_rag + age_dec + age_dec^2 + is_male
        X_log = np.column_stack([np.ones(len(comb)), z_rag, age_dec, age_dec ** 2, is_male])
        b_log, se_log, _, p_log = fit_logistic_mle(X_log, is_case)

        or_val = float(np.exp(b_log[1]))
        or_lo = float(np.exp(b_log[1] - 1.96 * se_log[1]))
        or_hi = float(np.exp(b_log[1] + 1.96 * se_log[1]))

        rows.append({
            "code": code,
            "pathology": name,
            "n_patients": int(len(sub)),
            "mean_age": float(sub["true_age"].mean()),
            "raw_rag_mean": float(np.mean(d_raw)),
            "raw_rag_ci95": float(1.96 * np.std(d_raw, ddof=1) / np.sqrt(len(sub))),
            "corr_rag_mean": float(np.mean(d_rag)),
            "corr_rag_sd": float(np.std(d_rag, ddof=1)),
            "corr_rag_ci95": float(1.96 * np.std(d_rag, ddof=1) / np.sqrt(len(sub))),
            "cohens_d": d_eff,
            "mwu_p": float(p_mwu),
            "adj_delta_rag_yrs": float(b_ols[1]),
            "adj_delta_se": float(se_ols[1]),
            "adj_delta_ci_lo": float(b_ols[1] - 1.96 * se_ols[1]),
            "adj_delta_ci_hi": float(b_ols[1] + 1.96 * se_ols[1]),
            "adj_delta_p": float(p_ols[1]),
            "or_per_sd": or_val,
            "or_ci_lo": or_lo,
            "or_ci_hi": or_hi,
            "or_p": float(p_log[1]),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["mwu_p_fdr"] = false_discovery_control(df["mwu_p"].to_numpy(), method="bh")
        df["adj_delta_p_fdr"] = false_discovery_control(df["adj_delta_p"].to_numpy(), method="bh")
        df["or_p_fdr"] = false_discovery_control(df["or_p"].to_numpy(), method="bh")
        df = df.sort_values("or_per_sd", ascending=False).reset_index(drop=True)
    return df


def analyze_comorbidity_burden(
    healthy_df: pd.DataFrame,
    diseased_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict]:
    """Dose-response across 0 (Healthy), 1 (Single Pathology), and 2+ (Multimorbid)."""
    comb = pd.concat(
        [
            healthy_df[["true_age", "Patient Sex", "age_gap_raw", "age_gap_corr"]].assign(n_diseases=0),
            diseased_df[["true_age", "Patient Sex", "age_gap_raw", "age_gap_corr", "n_diseases"]],
        ],
        ignore_index=True,
    )
    comb["burden_group"] = np.where(
        comb["n_diseases"] == 0,
        "0 (Healthy)",
        np.where(comb["n_diseases"] == 1, "1 (Single)", "2+ (Multimorbid)"),
    )

    order = ["0 (Healthy)", "1 (Single)", "2+ (Multimorbid)"]
    rows = []
    groups = []
    for label in order:
        sub = comb[comb["burden_group"] == label]
        vals = sub["age_gap_corr"].to_numpy(dtype=np.float64)
        groups.append(vals)
        rows.append({
            "burden_group": label,
            "n_patients": int(len(sub)),
            "mean_age": float(sub["true_age"].mean()),
            "raw_rag_mean": float(sub["age_gap_raw"].mean()),
            "corr_rag_mean": float(np.mean(vals)),
            "corr_rag_sd": float(np.std(vals, ddof=1)),
            "corr_rag_ci95": float(1.96 * np.std(vals, ddof=1) / np.sqrt(len(sub))),
        })

    h_kw, p_kw = stats.kruskal(*groups)
    rho, p_rho = spearmanr(comb["n_diseases"], comb["age_gap_corr"])

    # Age + age^2 + sex adjusted linear trend per additional disease
    age_dec = (comb["true_age"].to_numpy(dtype=np.float64) - comb["true_age"].mean()) / 10.0
    is_male = (comb["Patient Sex"].fillna("").str.strip().str.lower() == "male").to_numpy(dtype=np.float64)
    X = np.column_stack([
        np.ones(len(comb)),
        comb["n_diseases"].to_numpy(dtype=np.float64),
        age_dec,
        age_dec ** 2,
        is_male,
    ])
    beta, se, _, p_ols = fit_ols(X, comb["age_gap_corr"].to_numpy(dtype=np.float64))

    trend_stats = {
        "kruskal_H": float(h_kw),
        "kruskal_p": float(p_kw),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho),
        "adj_slope_per_disease_yrs": float(beta[1]),
        "adj_slope_se": float(se[1]),
        "adj_slope_p": float(p_ols[1]),
    }
    return pd.DataFrame(rows), trend_stats


def analyze_unilateral_pathology(diseased_df: pd.DataFrame) -> pd.DataFrame:
    """Paired within-patient test on strictly unilateral patients (1 normal eye, 1 diseased eye)."""
    l_kw = diseased_df["Left-Diagnostic Keywords"].fillna("").str.strip().str.lower()
    r_kw = diseased_df["Right-Diagnostic Keywords"].fillna("").str.strip().str.lower()
    l_norm = l_kw == "normal fundus"
    r_norm = r_kw == "normal fundus"

    uni = diseased_df[l_norm ^ r_norm].copy()
    if uni.empty:
        return pd.DataFrame()

    left_healthy = l_norm.loc[uni.index].to_numpy()
    uni["pred_healthy_eye"] = np.where(left_healthy, uni["pred_left"], uni["pred_right"])
    uni["pred_diseased_eye"] = np.where(left_healthy, uni["pred_right"], uni["pred_left"])
    uni["delta"] = uni["pred_diseased_eye"] - uni["pred_healthy_eye"]

    def _row(label: str, sub: pd.DataFrame) -> Dict:
        delta = sub["delta"].to_numpy(dtype=np.float64)
        _, p_w = wilcoxon(delta) if len(sub) >= 6 else (np.nan, np.nan)
        return {
            "cohort": label,
            "n_unilateral": int(len(sub)),
            "mean_age": float(sub["true_age"].mean()),
            "mean_pred_healthy_eye": float(sub["pred_healthy_eye"].mean()),
            "mean_pred_diseased_eye": float(sub["pred_diseased_eye"].mean()),
            "mean_delta_yrs": float(np.mean(delta)),
            "median_delta_yrs": float(np.median(delta)),
            "std_delta_yrs": float(np.std(delta, ddof=1)) if len(sub) > 1 else 0.0,
            "wilcoxon_p": float(p_w),
        }

    rows = [_row("All Unilateral Patients", uni)]
    for code, name in PATHOLOGY_MAP.items():
        if code in uni.columns:
            sub = uni[uni[code] == 1]
            if len(sub) >= 10:
                rows.append(_row(f"{code} - {name}", sub))

    out = pd.DataFrame(rows)
    if len(out) > 1:
        sub_p = out.loc[1:, "wilcoxon_p"].to_numpy()
        valid = ~np.isnan(sub_p)
        fdr = np.full_like(sub_p, np.nan)
        if valid.any():
            fdr[valid] = false_discovery_control(sub_p[valid], method="bh")
        out["wilcoxon_p_fdr"] = np.concatenate([[np.nan], fdr])
    return out


def analyze_sex_and_age_strata(healthy_df: pd.DataFrame, diseased_df: pd.DataFrame) -> pd.DataFrame:
    """Compare RAG by sex and female age strata (<55 vs >=55, menopausal proxy)."""
    rows: List[Dict] = []
    for cohort_name, df in [("Healthy Test", healthy_df), ("Diseased Cohort", diseased_df)]:
        sex = df["Patient Sex"].fillna("").str.strip().str.lower()
        m_vals = df.loc[sex == "male", "age_gap_corr"].to_numpy(dtype=np.float64)
        f_vals = df.loc[sex == "female", "age_gap_corr"].to_numpy(dtype=np.float64)
        f_young = df.loc[(sex == "female") & (df["true_age"] < 55), "age_gap_corr"].to_numpy(dtype=np.float64)
        f_old = df.loc[(sex == "female") & (df["true_age"] >= 55), "age_gap_corr"].to_numpy(dtype=np.float64)

        for comp, a, b in [
            ("Male vs Female", m_vals, f_vals),
            ("Female >=55 vs Female <55", f_old, f_young),
            ("Female >=55 vs Male", f_old, m_vals),
        ]:
            if len(a) >= 5 and len(b) >= 5:
                t_val, p_val = ttest_ind(a, b, equal_var=False)
                rows.append({
                    "cohort": cohort_name,
                    "comparison": comp,
                    "n_a": int(len(a)),
                    "n_b": int(len(b)),
                    "mean_a": float(np.mean(a)),
                    "mean_b": float(np.mean(b)),
                    "diff_a_minus_b": float(np.mean(a) - np.mean(b)),
                    "cohens_d": cohens_d(a, b),
                    "welch_t": float(t_val),
                    "welch_p": float(p_val),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_raw_vs_corrected_rag(
    healthy_df: pd.DataFrame,
    path_df: pd.DataFrame,
    save_path: Path,
) -> None:
    h_raw = healthy_df["age_gap_raw"].to_numpy()
    h_corr = healthy_df["age_gap_corr"].to_numpy()
    healthy_row = pd.DataFrame([{
        "pathology": "Normal (Healthy)",
        "n_patients": len(healthy_df),
        "raw_rag_mean": float(np.mean(h_raw)),
        "raw_rag_ci95": float(1.96 * np.std(h_raw, ddof=1) / np.sqrt(len(h_raw))),
        "corr_rag_mean": float(np.mean(h_corr)),
        "corr_rag_ci95": float(1.96 * np.std(h_corr, ddof=1) / np.sqrt(len(h_corr))),
        "adj_delta_p_fdr": 1.0,
    }])
    plot_df = pd.concat(
        [healthy_row, path_df.sort_values("corr_rag_mean", ascending=False)],
        ignore_index=True,
    )

    y_pos = np.arange(len(plot_df))
    h = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.barh(
        y_pos - h / 2,
        plot_df["raw_rag_mean"],
        height=h,
        xerr=plot_df["raw_rag_ci95"],
        capsize=3,
        color="#9aa5b1",
        alpha=0.85,
        label="Raw RAG (confounded by age)",
    )
    ax.barh(
        y_pos + h / 2,
        plot_df["corr_rag_mean"],
        height=h,
        xerr=plot_df["corr_rag_ci95"],
        capsize=3,
        color="#2b6cb0",
        alpha=0.92,
        label="Age-Corrected RAG (healthy-calibrated)",
    )
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1)

    labels = [
        f"{r['pathology']} (n={int(r['n_patients'])})"
        + (" *" if r["adj_delta_p_fdr"] < 0.05 else "")
        for _, r in plot_df.iterrows()
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean Retinal Age Gap ± 95% CI (years)")
    ax.set_title("Raw vs. Age-Corrected Retinal Age Gap Across OIA-ODIR Cohorts (* p_FDR < 0.05)")
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_odds_ratios_forest(path_df: pd.DataFrame, save_path: Path) -> None:
    df = path_df.sort_values("or_per_sd", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1)

    for i, r in df.iterrows():
        sig = r["or_p_fdr"] < 0.05
        color = "#c53030" if sig else "#4a5568"
        mfc = color if sig else "white"
        xerr = [[r["or_per_sd"] - r["or_ci_lo"]], [r["or_ci_hi"] - r["or_per_sd"]]]
        ax.errorbar(
            r["or_per_sd"],
            i,
            xerr=xerr,
            fmt="o",
            color=color,
            markerfacecolor=mfc,
            markersize=7,
            capsize=4,
            linewidth=1.8,
        )
        ax.text(
            r["or_ci_hi"] + 0.03,
            i,
            f"OR={r['or_per_sd']:.2f} [{r['or_ci_lo']:.2f}, {r['or_ci_hi']:.2f}]",
            va="center",
            fontsize=8.5,
            color=color,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['pathology']} (n={int(r['n_patients'])})" for _, r in df.iterrows()])
    ax.set_xlabel("Adjusted Odds Ratio per 1-SD Increase in RAG (95% CI)")
    ax.set_title("Pathology Associations with Retinal Age Gap (Adjusted for Age, Age², Sex)")
    x_max = max(df["or_ci_hi"].max() + 0.55, 1.8)
    ax.set_xlim(min(0.65, df["or_ci_lo"].min() - 0.1), x_max)

    # Legend proxies
    ax.plot([], [], "o", color="#c53030", markerfacecolor="#c53030", label="p_FDR < 0.05")
    ax.plot([], [], "o", color="#4a5568", markerfacecolor="white", label="p_FDR ≥ 0.05")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_comorbidity_dose_response(
    healthy_df: pd.DataFrame,
    diseased_df: pd.DataFrame,
    burden_df: pd.DataFrame,
    trend_stats: Dict,
    save_path: Path,
) -> None:
    groups = [
        healthy_df["age_gap_corr"].to_numpy(),
        diseased_df.loc[diseased_df["n_diseases"] == 1, "age_gap_corr"].to_numpy(),
        diseased_df.loc[diseased_df["n_diseases"] >= 2, "age_gap_corr"].to_numpy(),
    ]
    labels = [
        f"{r['burden_group']}\n(n={int(r['n_patients'])})" for _, r in burden_df.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bp = ax.boxplot(groups, tick_labels=labels, widths=0.45, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], ["#cbd5e0", "#90cdf4", "#feb2b2"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    x_idx = np.arange(1, len(groups) + 1)
    ax.errorbar(
        x_idx,
        burden_df["corr_rag_mean"],
        yerr=burden_df["corr_rag_ci95"],
        fmt="D-",
        color="#1a202c",
        capsize=4,
        linewidth=1.8,
        markersize=6,
        label="Mean ± 95% CI",
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_ylabel("Age-Corrected Retinal Age Gap (years)")
    ax.set_title(
        f"Comorbidity Dose-Response (Spearman ρ={trend_stats['spearman_rho']:+.3f}, "
        f"p={trend_stats['spearman_p']:.3g} | Adj slope={trend_stats['adj_slope_per_disease_yrs']:+.2f} yr/disease)"
    )
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3-seed ensemble Retinal Age Gap analysis on diseased cohorts.")
    parser.add_argument(
        "--run-ids",
        nargs="+",
        default=["coral_s14", "coral_s25", "coral_s42"],
        help="List of run IDs to average into an ensemble.",
    )
    parser.add_argument(
        "--correction",
        type=str,
        choices=["residual", "cole"],
        default="residual",
        help="Age-bias correction method fit on healthy val: 'residual' (Beheshti/Smith) or 'cole' (Trofimova).",
    )
    parser.add_argument("--tag", type=str, default=None, help="Output folder suffix (default: auto from run-ids).")
    parser.add_argument("--checkpoints-dir", type=str, default=CFG["save_dir"])
    parser.add_argument("--splits-dir", type=str, default=CFG["splits_dir"])
    parser.add_argument("--results-dir", type=str, default=CFG["results_dir"])
    parser.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    parser.add_argument("--num-workers", type=int, default=CFG["num_workers"])
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoints_dir = Path(args.checkpoints_dir)
    splits_dir = Path(args.splits_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    tag = args.tag or f"{'_'.join(args.run_ids)}_{args.correction}"
    out_dir = results_dir / f"diseased_rag_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Building {len(args.run_ids)}-Seed Ensemble: {args.run_ids} (correction={args.correction}) ===")

    val_dfs, test_dfs, diseased_dfs = [], [], []
    for rid in args.run_ids:
        val_path = checkpoints_dir / rid / "val_predictions.csv"
        if not val_path.is_file():
            raise FileNotFoundError(f"Validation predictions not found at {val_path}")
        val_dfs.append(pd.read_csv(val_path))
        test_dfs.append(_load_test_predictions(rid, checkpoints_dir, splits_dir, results_dir))
        diseased_dfs.append(
            _load_or_run_diseased(
                rid, checkpoints_dir, splits_dir, results_dir, args.batch_size, args.num_workers, args.device
            )
        )

    meta_cols = [
        "Patient Sex",
        "Left-Diagnostic Keywords",
        "Right-Diagnostic Keywords",
        "age_bracket",
        "N",
        *PATHOLOGY_COLS,
    ]
    val_ens, val_seed_sd = build_seed_ensemble(val_dfs, meta_cols=[])
    test_ens, test_seed_sd = build_seed_ensemble(test_dfs, meta_cols=meta_cols)
    diseased_ens, dis_seed_sd = build_seed_ensemble(diseased_dfs, meta_cols=meta_cols)

    # Count active pathologies per diseased patient
    present_cols = [c for c in PATHOLOGY_COLS if c in diseased_ens.columns]
    diseased_ens["n_diseases"] = diseased_ens[present_cols].sum(axis=1).astype(int)

    # Healthy-only linear calibration on 3-seed ensemble val set
    lr = LinearRegression()
    lr.fit(val_ens["true_age"].to_numpy().reshape(-1, 1), val_ens["pred_age"].to_numpy())
    alpha = float(lr.coef_[0])
    beta = float(lr.intercept_)

    test_ens = apply_calibration(test_ens, alpha, beta, method=args.correction)
    diseased_ens = apply_calibration(diseased_ens, alpha, beta, method=args.correction)

    # Standardize RAG relative to healthy test distribution
    h_mean = float(test_ens["age_gap_corr"].mean())
    h_std = float(test_ens["age_gap_corr"].std(ddof=1))
    test_ens["z_rag"] = (test_ens["age_gap_corr"] - h_mean) / h_std
    diseased_ens["z_rag"] = (diseased_ens["age_gap_corr"] - h_mean) / h_std

    # Save ensemble patient-level predictions
    test_ens.to_csv(out_dir / "healthy_test_ensemble_rag.csv", index=False)
    diseased_ens.to_csv(out_dir / "diseased_ensemble_rag.csv", index=False)

    # Ensemble accuracy & calibration summary
    test_metrics = compute_age_metrics(test_ens["true_age"].to_numpy(), test_ens["pred_age"].to_numpy())
    r_raw_h, _ = pearsonr(test_ens["true_age"], test_ens["age_gap_raw"])
    r_corr_h, _ = pearsonr(test_ens["true_age"], test_ens["age_gap_corr"])
    print(
        f"\nHealthy Ensemble Test (N={len(test_ens)}): MAE={test_metrics['mae']:.2f}, "
        f"r={test_metrics['pearson_r']:.3f}, R²={test_metrics['r2']:.3f}, slope={test_metrics['cal_slope']:.3f} | "
        f"Inter-seed SD={test_seed_sd:.2f} yrs (diseased={dis_seed_sd:.2f} yrs)"
    )
    print(
        f"Healthy Val Calibration (N={len(val_ens)}): y_hat = {alpha:.4f} * y + {beta:.4f} | "
        f"Test RAG-age r: {r_raw_h:+.3f} -> {r_corr_h:+.3f}"
    )

    # 1. Per-pathology vs healthy (all + isolated)
    path_all = analyze_pathologies(test_ens, diseased_ens, isolated_only=False)
    path_iso = analyze_pathologies(test_ens, diseased_ens, isolated_only=True)
    path_all.to_csv(out_dir / "pathology_rag_all.csv", index=False)
    path_iso.to_csv(out_dir / "pathology_rag_isolated.csv", index=False)

    print("\n=== Per-Pathology RAG vs. Healthy Test Controls (All Patients with Pathology) ===")
    cols_show = [
        "code", "pathology", "n_patients", "mean_age", "raw_rag_mean", "corr_rag_mean",
        "adj_delta_rag_yrs", "adj_delta_p_fdr", "or_per_sd", "or_p_fdr", "cohens_d",
    ]
    print(path_all[cols_show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if not path_iso.empty:
        print("\n=== Isolated (Single-Pathology Only) RAG vs. Healthy Test Controls ===")
        print(path_iso[cols_show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 2. Comorbidity dose-response
    burden_df, trend_stats = analyze_comorbidity_burden(test_ens, diseased_ens)
    burden_df.to_csv(out_dir / "comorbidity_dose_response.csv", index=False)
    print("\n=== Comorbidity Burden Dose-Response ===")
    print(burden_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(
        f"Kruskal-Wallis H={trend_stats['kruskal_H']:.2f} (p={trend_stats['kruskal_p']:.3g}) | "
        f"Spearman rho={trend_stats['spearman_rho']:+.3f} (p={trend_stats['spearman_p']:.3g}) | "
        f"Adj slope={trend_stats['adj_slope_per_disease_yrs']:+.2f} ± {trend_stats['adj_slope_se']:.2f} yr/disease "
        f"(p={trend_stats['adj_slope_p']:.3g})"
    )

    # 3. Within-patient unilateral pathology
    uni_df = analyze_unilateral_pathology(diseased_ens)
    if not uni_df.empty:
        uni_df.to_csv(out_dir / "unilateral_pathology_within_patient.csv", index=False)
        print("\n=== Within-Patient Unilateral Pathology (Diseased Eye - Healthy Fellow Eye) ===")
        print(uni_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 4. Sex & age-strata check
    sex_df = analyze_sex_and_age_strata(test_ens, diseased_ens)
    if not sex_df.empty:
        sex_df.to_csv(out_dir / "sex_and_age_strata.csv", index=False)
        print("\n=== Sex & Age-Strata (<55 vs >=55) Comparisons ===")
        print(sex_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Save summary metadata JSON
    summary = {
        "run_ids": args.run_ids,
        "correction_method": args.correction,
        "val_calibration": {"n": int(len(val_ens)), "alpha": alpha, "beta": beta},
        "healthy_test_metrics": test_metrics,
        "healthy_test_rag_mean": h_mean,
        "healthy_test_rag_std": h_std,
        "healthy_test_rag_age_r_raw": float(r_raw_h),
        "healthy_test_rag_age_r_corr": float(r_corr_h),
        "inter_seed_sd_val": val_seed_sd,
        "inter_seed_sd_test": test_seed_sd,
        "inter_seed_sd_diseased": dis_seed_sd,
        "comorbidity_trend": trend_stats,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # 5. Publication-ready figures
    if not path_all.empty:
        plot_raw_vs_corrected_rag(test_ens, path_all, out_dir / "fig1_raw_vs_corrected_rag.png")
        plot_odds_ratios_forest(path_all, out_dir / "fig2_odds_ratios_forest.png")
    plot_comorbidity_dose_response(
        test_ens, diseased_ens, burden_df, trend_stats, out_dir / "fig3_comorbidity_dose_response.png"
    )

    print(f"\nAll tables and figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
