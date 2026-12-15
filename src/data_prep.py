"""Patient-level age-stratified Train/Val/Test split generator for OIA-ODIR.

Separates:
  1. Healthy cohort (N == 1, adult ages [min_age, max_age]) -> train.csv, val.csv, test.csv
  2. Diseased cohort (N == 0, adult ages [min_age, max_age]) -> diseased_eval.csv
Computes training-only summary statistics (AGE_MEAN, AGE_STD, smoothed inverse-frequency weights)
and logs the Dummy Mean Predictor baseline MAE on Val and Test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import CFG


def assign_age_bracket(ages: pd.Series) -> pd.Series:
    return pd.cut(
        ages,
        bins=CFG["eval_bins"],
        labels=CFG["eval_labels"],
        right=False,
    ).astype(str)


def compute_train_stats(train_df: pd.DataFrame, alpha: float) -> Dict:
    ages = train_df["Patient Age"].astype(float).to_numpy()
    age_mean = float(np.mean(ages))
    age_std = float(np.std(ages, ddof=0))

    bracket_counts = train_df["age_bracket"].value_counts().to_dict()
    raw_weights = {b: 1.0 / (float(c) ** alpha) for b, c in bracket_counts.items()}

    # Normalize so mean sample weight across the training set is exactly 1.0
    sample_raw = train_df["age_bracket"].map(raw_weights).to_numpy(dtype=float)
    norm_factor = float(np.mean(sample_raw))
    norm_weights = {b: float(w / norm_factor) for b, w in raw_weights.items()}

    return {
        "n_train_patients": int(len(train_df)),
        "age_mean": age_mean,
        "age_std": age_std,
        "freq_weight_alpha": alpha,
        "bracket_counts": {k: int(v) for k, v in bracket_counts.items()},
        "bracket_weights": norm_weights,
    }


def prepare_splits(
    annotations_path: Path,
    images_dir: Path,
    out_dir: Path,
    min_age: int = 18,
    max_age: int = 90,
    split_seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    freq_weight_alpha: float = 0.35,
) -> None:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    df = pd.read_csv(annotations_path)
    initial_rows = len(df)

    # Filter age range and ensure valid numeric age
    df = df.dropna(subset=["Patient Age", "Left-Fundus", "Right-Fundus"]).copy()
    df["Patient Age"] = df["Patient Age"].astype(float)
    df = df[(df["Patient Age"] >= min_age) & (df["Patient Age"] <= max_age)].copy()

    # Verify both left and right fundus images exist
    left_exists = df["Left-Fundus"].apply(lambda fn: (images_dir / str(fn)).is_file())
    right_exists = df["Right-Fundus"].apply(lambda fn: (images_dir / str(fn)).is_file())
    missing_count = int((~(left_exists & right_exists)).sum())
    df = df[left_exists & right_exists].copy()

    # Deduplicate by patient ID if any
    df = df.drop_duplicates(subset=["ID"]).reset_index(drop=True)
    df["age_bracket"] = assign_age_bracket(df["Patient Age"])

    healthy_df = df[df["N"] == 1].reset_index(drop=True)
    diseased_df = df[df["N"] == 0].reset_index(drop=True)

    # Patient-level age-stratified split on healthy cohort
    train_df, temp_df = train_test_split(
        healthy_df,
        test_size=(1.0 - train_ratio),
        random_state=split_seed,
        stratify=healthy_df["age_bracket"],
    )
    rel_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test_ratio,
        random_state=split_seed,
        stratify=temp_df["age_bracket"],
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Assert zero patient overlap across splits
    assert set(train_df["ID"]).isdisjoint(set(val_df["ID"]))
    assert set(train_df["ID"]).isdisjoint(set(test_df["ID"]))
    assert set(val_df["ID"]).isdisjoint(set(test_df["ID"]))

    stats = compute_train_stats(train_df, alpha=freq_weight_alpha)
    stats["min_age"] = min_age
    stats["max_age"] = max_age
    stats["split_seed"] = split_seed
    stats["n_val_patients"] = int(len(val_df))
    stats["n_test_patients"] = int(len(test_df))
    stats["n_diseased_patients"] = int(len(diseased_df))

    # Attach sample_weight column to train_df (and 1.0 to val/test/diseased)
    train_df["sample_weight"] = train_df["age_bracket"].map(stats["bracket_weights"]).astype(float)
    val_df["sample_weight"] = 1.0
    test_df["sample_weight"] = 1.0
    diseased_df["sample_weight"] = 1.0

    # Dummy Mean Predictor baseline anchor
    mu = stats["age_mean"]
    for split_name, sdf in [("val", val_df), ("test", test_df)]:
        y = sdf["Patient Age"].to_numpy(dtype=float)
        dummy_mae = float(np.mean(np.abs(y - mu)))
        tail_mask = (y < CFG["tail_young_max"]) | (y >= CFG["tail_old_min"])
        dummy_tail_mae = float(np.mean(np.abs(y[tail_mask] - mu)))
        stats[f"dummy_{split_name}_mae"] = dummy_mae
        stats[f"dummy_{split_name}_tail_mae"] = dummy_tail_mae

    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)
    diseased_df.to_csv(out_dir / "diseased_eval.csv", index=False)

    with open(out_dir / "split_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("=== OIA-ODIR Data Split Summary ===")
    print(f"Total annotations: {initial_rows} | Filtered [{min_age}, {max_age}] & valid pairs: {len(df)} (missing imgs: {missing_count})")
    print(f"Healthy (N==1): {len(healthy_df)} -> Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    print(f"Diseased (N==0): {len(diseased_df)} -> saved to diseased_eval.csv")
    print(f"Train Age: mean={stats['age_mean']:.2f}, std={stats['age_std']:.2f}")
    print(f"Dummy Mean Baseline -> Val MAE: {stats['dummy_val_mae']:.3f} (Tail: {stats['dummy_val_tail_mae']:.3f}) | "
          f"Test MAE: {stats['dummy_test_mae']:.3f} (Tail: {stats['dummy_test_tail_mae']:.3f})")
    print("\nBracket distribution (Train / Val / Test):")
    for b in CFG["eval_labels"]:
        tr_c = int((train_df["age_bracket"] == b).sum())
        va_c = int((val_df["age_bracket"] == b).sum())
        te_c = int((test_df["age_bracket"] == b).sum())
        w = stats["bracket_weights"].get(b, 1.0)
        print(f"  {b:>5s}: Train={tr_c:4d} | Val={va_c:3d} | Test={te_c:3d} | freq_weight={w:.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create patient-level age-stratified splits for OIA-ODIR.")
    parser.add_argument("--annotations", type=str, default=CFG["annotations_csv"])
    parser.add_argument("--images-dir", type=str, default=CFG["processed_raw_dir"])
    parser.add_argument("--out-dir", type=str, default=CFG["splits_dir"])
    parser.add_argument("--min-age", type=int, default=CFG["min_age"])
    parser.add_argument("--max-age", type=int, default=CFG["max_age"])
    parser.add_argument("--seed", type=int, default=CFG["split_seed"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_splits(
        annotations_path=Path(args.annotations),
        images_dir=Path(args.images_dir),
        out_dir=Path(args.out_dir),
        min_age=args.min_age,
        max_age=args.max_age,
        split_seed=args.seed,
        train_ratio=CFG["train_ratio"],
        val_ratio=CFG["val_ratio"],
        test_ratio=CFG["test_ratio"],
        freq_weight_alpha=CFG["freq_weight_alpha"],
    )
