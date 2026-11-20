"""Controlled training script for RETFound retinal biological age estimation.

Supports 4 loss-function arms under identical backbone freeze, augmentations,
uniform sampler, and optimizer schedule:
  - smooth_l1
  - weighted_smooth_l1
  - coral
  - focal_coral
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import CFG
from src.dataset import BilateralFundusAgeDataset, build_transforms
from src.losses import build_loss, decode_coral_expected_age, labels_to_coral_levels
from src.metrics import compute_age_metrics
from src.models import RETFoundAgeModel
from tqdm import tqdm


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model: RETFoundAgeModel,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    is_coral: bool,
    num_classes: int,
    age_mean: float,
    age_std: float,
    min_age: int,
    bin_step: int,
    scaler: torch.amp.GradScaler | None,
) -> Tuple[float, float]:
    model.train()
    device_type = device.type
    use_amp = device_type in {"cuda", "mps"}
    amp_dtype = torch.float16 if device_type == "cuda" else torch.bfloat16

    total_loss = 0.0
    total_samples = 0
    all_preds, all_targets = [], []

    for batch in tqdm(loader, desc=f"Training", leave=False):
        left_img = batch["left_img"].to(device, non_blocking=True)
        right_img = batch["right_img"].to(device, non_blocking=True)
        raw_age = batch["raw_age"].to(device, non_blocking=True)
        age_norm = batch["age_norm"].to(device, non_blocking=True)
        age_bin = batch["age_bin"].to(device, non_blocking=True)
        sample_w = batch["sample_weight"].to(device, non_blocking=True)

        # Bilateral batch doubling: process left & right eyes independently
        images = torch.cat([left_img, right_img], dim=0)
        raw_ages_2b = torch.cat([raw_age, raw_age], dim=0)
        weights_2b = torch.cat([sample_w, sample_w], dim=0)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
            outputs = model(images)
            if is_coral:
                bins_2b = torch.cat([age_bin, age_bin], dim=0)
                levels = labels_to_coral_levels(bins_2b, num_classes=num_classes)
                loss = criterion(outputs, levels, weights_2b)
                pred_years = decode_coral_expected_age(outputs.float(), min_age=min_age, bin_step=bin_step)
            else:
                targets_2b = torch.cat([age_norm, age_norm], dim=0)
                loss = criterion(outputs, targets_2b, weights_2b)
                pred_years = outputs.float() * age_std + age_mean

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        bsz = images.size(0)
        total_loss += float(loss.item()) * bsz
        total_samples += bsz

        all_preds.append(pred_years.detach().cpu().numpy())
        all_targets.append(raw_ages_2b.detach().cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    train_mae = float(np.mean(np.abs(np.concatenate(all_preds) - np.concatenate(all_targets))))
    return avg_loss, train_mae


@torch.no_grad()
def evaluate_loader(
    model: RETFoundAgeModel,
    loader: DataLoader,
    device: torch.device,
    is_coral: bool,
    age_mean: float,
    age_std: float,
    min_age: int,
    bin_step: int,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Bilateral patient-level evaluation: average left & right eye predictions."""
    model.eval()
    device_type = device.type
    use_amp = device_type in {"cuda", "mps"}
    amp_dtype = torch.float16 if device_type == "cuda" else torch.bfloat16

    patient_ids, left_preds, right_preds, mean_preds, true_ages = [], [], [], [], []

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        left_img = batch["left_img"].to(device, non_blocking=True)
        right_img = batch["right_img"].to(device, non_blocking=True)
        raw_age = batch["raw_age"].numpy()
        pids = batch["patient_id"].numpy()

        with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
            out_l = model(left_img)
            out_r = model(right_img)

        if is_coral:
            pred_l = decode_coral_expected_age(out_l.float(), min_age=min_age, bin_step=bin_step)
            pred_r = decode_coral_expected_age(out_r.float(), min_age=min_age, bin_step=bin_step)
        else:
            pred_l = out_l.float() * age_std + age_mean
            pred_r = out_r.float() * age_std + age_mean

        pred_patient = 0.5 * (pred_l + pred_r)

        patient_ids.extend(pids.tolist())
        left_preds.extend(pred_l.detach().cpu().numpy().tolist())
        right_preds.extend(pred_r.detach().cpu().numpy().tolist())
        mean_preds.extend(pred_patient.detach().cpu().numpy().tolist())
        true_ages.extend(raw_age.tolist())

    y_true = np.array(true_ages, dtype=np.float64)
    y_pred = np.array(mean_preds, dtype=np.float64)
    metrics = compute_age_metrics(y_true, y_pred)

    pred_df = pd.DataFrame({
        "ID": patient_ids,
        "true_age": true_ages,
        "pred_left": left_preds,
        "pred_right": right_preds,
        "pred_age": mean_preds,
        "abs_err": np.abs(y_pred - y_true),
        "age_gap": y_pred - y_true,
    })
    return metrics, pred_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RETFound for retinal biological age estimation.")
    parser.add_argument(
        "--loss-fn",
        type=str,
        required=True,
        choices=["smooth_l1", "weighted_smooth_l1", "coral", "focal_coral"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--stream", type=str, choices=["raw", "clahe"], default="raw")
    parser.add_argument("--splits-dir", type=str, default=CFG["splits_dir"])
    parser.add_argument("--bin-step", type=int, default=CFG["coral_bin_step"])
    parser.add_argument("--gamma", type=float, default=CFG["focal_gamma"])
    parser.add_argument("--epochs", type=int, default=CFG["num_epochs"])
    parser.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    parser.add_argument("--backbone-lr", type=float, default=CFG["backbone_lr"])
    parser.add_argument("--head-lr", type=float, default=CFG["head_lr"])
    parser.add_argument("--patience", type=int, default=CFG["early_stopping_patience"])
    parser.add_argument("--num-workers", type=int, default=CFG["num_workers"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-batches", type=int, default=None, help="Optional cap for smoke testing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = select_device(args.device)

    run_id = args.run_id or f"{args.loss_fn}_{args.stream}_s{args.seed}"
    ckpt_dir = Path(CFG["save_dir"]) / run_id
    log_dir = Path(CFG["logs_dir"]) / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    splits_dir = Path(args.splits_dir)
    with open(splits_dir / "split_stats.json", "r") as f:
        stats = json.load(f)

    age_mean = float(stats["age_mean"])
    age_std = float(stats["age_std"])
    min_age = int(stats["min_age"])
    max_age = int(stats["max_age"])

    images_dir = Path(CFG["processed_raw_dir"] if args.stream == "raw" else CFG["processed_clahe_dir"])
    is_coral = args.loss_fn in {"coral", "focal_coral"}
    head_type = "coral" if is_coral else "regression"
    num_classes = (max_age - min_age) // args.bin_step

    train_tf, eval_tf = build_transforms(CFG["image_size"])
    train_ds = BilateralFundusAgeDataset(
        splits_dir / "train.csv", images_dir, train_tf, age_mean, age_std, min_age, max_age, args.bin_step
    )
    val_ds = BilateralFundusAgeDataset(
        splits_dir / "val.csv", images_dir, eval_tf, age_mean, age_std, min_age, max_age, args.bin_step
    )
    test_ds = BilateralFundusAgeDataset(
        splits_dir / "test.csv", images_dir, eval_tf, age_mean, age_std, min_age, max_age, args.bin_step
    )

    if args.max_batches is not None:
        cap = args.max_batches * args.batch_size
        train_ds.df = train_ds.df.iloc[:cap].reset_index(drop=True)
        val_ds.df = val_ds.df.iloc[:cap].reset_index(drop=True)
        test_ds.df = test_ds.df.iloc[:cap].reset_index(drop=True)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin
    )

    model = RETFoundAgeModel(
        weights_path=CFG["baseline_weights"],
        head_type=head_type,
        num_classes=num_classes,
        proj_dim=CFG["proj_dim"],
        dropout=CFG["dropout"],
        unfreeze_from_block=CFG["unfreeze_from_block"],
        model_name=CFG["model_name"],
    ).to(device)

    criterion = build_loss(
        loss_fn=args.loss_fn,
        age_std=age_std,
        beta_years=CFG["smooth_l1_beta_years"],
        focal_gamma=args.gamma,
    )

    param_groups = model.get_optimizer_param_groups(
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        weight_decay=CFG["weight_decay"],
    )
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=CFG["eta_min"]
    )
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    run_meta = {
        "run_id": run_id,
        "loss_fn": args.loss_fn,
        "seed": args.seed,
        "stream": args.stream,
        "head_type": head_type,
        "bin_step": args.bin_step,
        "num_classes": num_classes,
        "focal_gamma": args.gamma,
        "epochs": args.epochs,
        "batch_size_patients": args.batch_size,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "weight_decay": CFG["weight_decay"],
        "unfreeze_from_block": CFG["unfreeze_from_block"],
        "age_mean": age_mean,
        "age_std": age_std,
        "min_age": min_age,
        "max_age": max_age,
        "device": str(device),
    }
    with open(ckpt_dir / "run_config.json", "w") as f:
        json.dump(run_meta, f, indent=2)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"=== Run: {run_id} | Loss: {args.loss_fn} | Stream: {args.stream} | Device: {device} ===")
    print(f"Params: {trainable_params/1e6:.2f}M trainable / {total_params/1e6:.2f}M total | "
          f"Head: {head_type} (K={num_classes}, step={args.bin_step})")
    print("Epoch | TrainLoss | TrainMAE | ValMAE | TailMAE | Slope |  r    |  R^2  | BB_LR    | Time")
    print("-" * 94)

    best_val_mae = float("inf")
    best_epoch = -1
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_mae = train_one_epoch(
            model, train_loader, criterion, optimizer, device, is_coral, num_classes,
            age_mean, age_std, min_age, args.bin_step, scaler,
        )
        val_metrics, _ = evaluate_loader(
            model, val_loader, device, is_coral, age_mean, age_std, min_age, args.bin_step
        )
        bb_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_mae": train_mae,
            "backbone_lr": bb_lr,
            "elapsed_sec": elapsed,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        pd.DataFrame(history).to_csv(log_dir / "history.csv", index=False)

        improved = val_metrics["mae"] < best_val_mae
        mark = ""
        if improved:
            best_val_mae = val_metrics["mae"]
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "run_config": run_meta,
                },
                ckpt_dir / "best_model.pth",
            )
            mark = " *BEST*"
        else:
            no_improve += 1

        print(
            f"{epoch:5d} | {train_loss:9.4f} | {train_mae:8.3f} | {val_metrics['mae']:6.3f} | "
            f"{val_metrics['tail_mae']:7.3f} | {val_metrics['cal_slope']:5.3f} | "
            f"{val_metrics['pearson_r']:5.3f} | {val_metrics['r2']:5.3f} | {bb_lr:8.2e} | {elapsed:5.1f}s{mark}"
        )

        if no_improve >= args.patience:
            print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}, Val MAE {best_val_mae:.3f}).")
            break

    # Final evaluation on Val and Test using best checkpoint
    best_ckpt = torch.load(ckpt_dir / "best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    val_metrics, val_preds = evaluate_loader(
        model, val_loader, device, is_coral, age_mean, age_std, min_age, args.bin_step
    )
    test_metrics, test_preds = evaluate_loader(
        model, test_loader, device, is_coral, age_mean, age_std, min_age, args.bin_step
    )

    val_preds.to_csv(ckpt_dir / "val_predictions.csv", index=False)
    test_preds.to_csv(ckpt_dir / "test_predictions.csv", index=False)

    summary = {
        **run_meta,
        "best_epoch": best_epoch,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    with open(ckpt_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest Epoch {best_epoch} -> Val MAE: {val_metrics['mae']:.3f} | "
          f"Test MAE: {test_metrics['mae']:.3f} | Test Tail MAE: {test_metrics['tail_mae']:.3f} | "
          f"Slope: {test_metrics['cal_slope']:.3f} | r: {test_metrics['pearson_r']:.3f} | R^2: {test_metrics['r2']:.3f}")


if __name__ == "__main__":
    main()
