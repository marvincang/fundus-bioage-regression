"""Generate ViT Grad-CAM visualizations for any saved RETFoundAgeModel checkpoint.

Supports all trained head types (regression, coral, heteroscedastic) by reading
architecture and normalization metadata directly from `best_model.pth`.

Examples:
  # 1. Single fundus image
  python gradcam.py \
      --checkpoint checkpoints/coral_s42/best_model.pth \
      --image data/processed/raw/0_left.png \
      --out-dir results/gradcam

  # 2. Sample patients from test.csv (stratified across age brackets by default)
  python gradcam.py \
      --checkpoint checkpoints/coral_s42/best_model.pth \
      --split-csv data/splits/test.csv \
      --num-samples 5 \
      --out-dir results/gradcam

  # 3. Specific patient IDs from test.csv (both eyes)
  python gradcam.py \
      --checkpoint checkpoints/coral_s42/best_model.pth \
      --split-csv data/splits/test.csv \
      --patient-ids 1000 1001 \
      --both-eyes \
      --out-dir results/gradcam
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from config import CFG
from src.dataset import build_transforms
from src.models import RETFoundAgeModel


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint_model(
    checkpoint_path: Path, device: torch.device
) -> Tuple[RETFoundAgeModel, Dict]:
    """Instantiate RETFoundAgeModel from a saved checkpoint's run_config & weights."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    run_cfg = ckpt.get("run_config", {})

    head_type = run_cfg.get("head_type", "regression")
    num_classes = int(run_cfg.get("num_classes", 24))
    unfreeze_from = int(run_cfg.get("unfreeze_from_block", CFG["unfreeze_from_block"]))

    model = RETFoundAgeModel(
        weights_path=None,  # Weights come directly from the saved checkpoint
        head_type=head_type,
        num_classes=num_classes,
        proj_dim=CFG["proj_dim"],
        dropout=CFG["dropout"],
        unfreeze_from_block=unfreeze_from,
        model_name=CFG["model_name"],
        drop_path_rate=0.0,  # Deterministic inference for Grad-CAM
    )

    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, run_cfg


def predict_age_differentiable(
    model: RETFoundAgeModel, x: torch.Tensor, run_cfg: Dict
) -> torch.Tensor:
    """Forward pass returning differentiable predicted age in years, shape (B,)."""
    out = model(x)
    age_mean = float(run_cfg.get("age_mean", 56.65))
    age_std = float(run_cfg.get("age_std", 11.05))
    min_age = float(run_cfg.get("min_age", CFG["min_age"]))
    bin_step = float(run_cfg.get("bin_step", CFG["coral_bin_step"]))

    if model.head_type == "coral":
        probs = torch.sigmoid(out)
        return min_age + 0.5 * bin_step + bin_step * probs.sum(dim=1)
    if model.head_type == "heteroscedastic":
        mu = out[:, 0]
        return mu * age_std + age_mean
    # regression
    return out * age_std + age_mean


class ViTGradCAM:
    """Grad-CAM for timm Vision Transformers (e.g. RETFound vit_large_patch16_224).

    Hooks a target transformer block's LayerNorm (`blocks[block_idx].norm1` by default),
    drops the CLS token, reshapes patch tokens to (B, C, H_p, W_p), and computes
    standard ReLU-weighted Grad-CAM upsampled to the input image size.
    """

    def __init__(self, model: RETFoundAgeModel, block_idx: int = -1) -> None:
        self.model = model
        self.target_layer = model.backbone.blocks[block_idx].norm1
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output) -> None:
        self._activations = output

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self._gradients = grad_out[0]

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    @staticmethod
    def _tokens_to_spatial(tensor: torch.Tensor) -> torch.Tensor:
        """Convert ViT sequence (B, 1 + N, C) -> spatial feature map (B, C, H, W)."""
        patch_tokens = tensor[:, 1:, :]  # drop CLS token
        bsz, n_patches, dim = patch_tokens.shape
        grid = int(round(math.sqrt(n_patches)))
        if grid * grid != n_patches:
            raise ValueError(f"Expected square patch grid, got {n_patches} patches.")
        return patch_tokens.reshape(bsz, grid, grid, dim).permute(0, 3, 1, 2).contiguous()

    def generate(
        self,
        x: torch.Tensor,
        run_cfg: Dict,
        direction: str = "positive",
    ) -> Tuple[np.ndarray, float]:
        """Compute Grad-CAM heatmap in [0, 1] of shape (H, W) and predicted age (years).

        Args:
            x: Preprocessed input tensor of shape (1, 3, H, W).
            run_cfg: Checkpoint run_config dictionary.
            direction: 'positive' highlights regions increasing predicted age;
                       'negative' highlights regions decreasing predicted age;
                       'abs' highlights both by magnitude.
        """
        self.model.zero_grad(set_to_none=True)

        # Temporarily ensure target layer receives gradients even if block was frozen
        orig_req_grad = x.requires_grad
        x = x.detach().requires_grad_(True)

        pred_age = predict_age_differentiable(self.model, x, run_cfg)
        target_scalar = pred_age.sum() if direction != "negative" else (-pred_age).sum()
        target_scalar.backward()

        x.requires_grad_(orig_req_grad)

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Failed to capture activations/gradients from ViT target layer.")

        acts = self._tokens_to_spatial(self._activations.detach())   # (1, C, 14, 14)
        grads = self._tokens_to_spatial(self._gradients.detach())    # (1, C, 14, 14)

        weights = grads.mean(dim=(2, 3), keepdim=True)               # (1, C, 1, 1)
        cam = (weights * acts).sum(dim=1, keepdim=True)              # (1, 1, 14, 14)
        cam = torch.abs(cam) if direction == "abs" else F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(x.shape[2], x.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-8:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, float(pred_age.detach().item())


def make_overlay(
    rgb_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45, cmap_name: str = "jet"
) -> Tuple[np.ndarray, np.ndarray]:
    """Blend normalized RGB image [0, 1] with Grad-CAM heatmap [0, 1]."""
    cmap = plt.get_cmap(cmap_name)
    colored_hm = cmap(heatmap)[..., :3]
    overlay = (1.0 - alpha) * rgb_img + alpha * colored_hm
    overlay = np.clip(overlay, 0.0, 1.0)
    return colored_hm, overlay


def save_single_panel(
    rgb_img: np.ndarray,
    heatmap: np.ndarray,
    overlay: np.ndarray,
    title: str,
    out_path: Path,
    cmap_name: str = "jet",
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=300)
    axes[0].imshow(rgb_img)
    axes[0].set_title("Fundus Image", fontsize=10)

    im = axes[1].imshow(heatmap, cmap=cmap_name, vmin=0.0, vmax=1.0)
    axes[1].set_title("ViT Grad-CAM", fontsize=10)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay", fontsize=10)

    for ax in axes:
        ax.axis("off")

    fig.suptitle(title, fontsize=11, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_grid_figure(
    records: List[Dict], out_path: Path, run_label: str, cmap_name: str = "jet"
) -> None:
    """Save a compact multi-patient comparison grid (Original vs. Grad-CAM Overlay)."""
    n = len(records)
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 6.2), dpi=300)
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col, rec in enumerate(records):
        axes[0, col].imshow(rec["rgb"])
        axes[0, col].set_title(rec["header"], fontsize=9, fontweight="bold")
        axes[0, col].axis("off")

        axes[1, col].imshow(rec["overlay"])
        axes[1, col].set_title(rec["sub"], fontsize=8.5, color="#334155")
        axes[1, col].axis("off")

    axes[0, 0].set_ylabel("Original", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=10, fontweight="bold")
    fig.suptitle(f"RETFound ViT-Large Grad-CAM — {run_label}", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def sample_from_csv(
    csv_path: Path,
    images_dir: Path,
    num_samples: int,
    patient_ids: Optional[List[int]],
    both_eyes: bool,
) -> List[Dict]:
    """Select fundus images from a split CSV (by ID or stratified across age brackets)."""
    df = pd.read_csv(csv_path)
    if patient_ids:
        selected = df[df["ID"].isin(patient_ids)].copy()
        if selected.empty:
            raise ValueError(f"None of patient IDs {patient_ids} found in {csv_path}")
    else:
        # Pick evenly across age quantiles / brackets so young, middle, and older eyes are shown
        df_sorted = df.sort_values("Patient Age").reset_index(drop=True)
        idxs = np.linspace(0, len(df_sorted) - 1, num=min(num_samples, len(df_sorted)), dtype=int)
        selected = df_sorted.iloc[idxs]

    items: List[Dict] = []
    for _, row in selected.iterrows():
        eyes = [("L", row["Left-Fundus"]), ("R", row["Right-Fundus"])] if both_eyes else [("L", row["Left-Fundus"])]
        for side, fname in eyes:
            img_path = images_dir / str(fname)
            if img_path.is_file():
                items.append({
                    "path": img_path,
                    "patient_id": int(row["ID"]),
                    "eye": side,
                    "true_age": float(row["Patient Age"]),
                })
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate ViT Grad-CAM overlays from a saved RETFoundAgeModel checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to saved checkpoint (e.g. checkpoints/coral_s42/best_model.pth).",
    )
    parser.add_argument(
        "--image",
        type=str,
        nargs="+",
        default=None,
        help="One or more fundus image paths for direct Grad-CAM generation.",
    )
    parser.add_argument(
        "--split-csv",
        type=str,
        default=None,
        help="Optional split CSV (e.g. data/splits/test.csv) to sample patients from.",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=None,
        help="Directory of preprocessed images (defaults to raw or clahe dir based on checkpoint stream).",
    )
    parser.add_argument("--num-samples", type=int, default=5, help="Number of patients to sample from --split-csv.")
    parser.add_argument("--patient-ids", type=int, nargs="+", default=None, help="Specific patient IDs from --split-csv.")
    parser.add_argument("--both-eyes", action="store_true", help="Generate Grad-CAM for both left and right eyes.")
    parser.add_argument(
        "--block-idx",
        type=int,
        default=-1,
        help="ViT transformer block index to hook (default: -1 = final block 23).",
    )
    parser.add_argument(
        "--direction",
        type=str,
        choices=["positive", "negative", "abs"],
        default="positive",
        help="Gradient sign: positive (older), negative (younger), or abs (both).",
    )
    parser.add_argument("--alpha", type=float, default=0.45, help="Heatmap overlay opacity in [0, 1].")
    parser.add_argument("--cmap", type=str, default="jet", help="Matplotlib colormap (e.g. jet, inferno, turbo).")
    parser.add_argument("--out-dir", type=str, default="results/gradcam", help="Output directory for PNGs.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, mps, cuda, or cpu.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, run_cfg = load_checkpoint_model(ckpt_path, device)
    run_id = run_cfg.get("run_id", ckpt_path.parent.name)
    stream = run_cfg.get("stream", "raw")
    print(f"Loaded {ckpt_path} | run_id={run_id} | head={model.head_type} | device={device}")

    _, eval_tf = build_transforms(image_size=CFG["image_size"])

    # Gather input items
    items: List[Dict] = []
    if args.image:
        for img_str in args.image:
            p = Path(img_str)
            if not p.is_file():
                raise FileNotFoundError(f"Image not found: {p}")
            items.append({"path": p, "patient_id": None, "eye": None, "true_age": None})
    else:
        csv_path = Path(args.split_csv) if args.split_csv else Path(CFG["splits_dir"]) / "test.csv"
        if args.images_dir:
            images_dir = Path(args.images_dir)
        else:
            images_dir = Path(CFG["processed_clahe_dir"] if stream == "clahe" else CFG["processed_raw_dir"])
        items = sample_from_csv(csv_path, images_dir, args.num_samples, args.patient_ids, args.both_eyes)

    if not items:
        raise RuntimeError("No valid fundus images found to process.")

    cam_engine = ViTGradCAM(model, block_idx=args.block_idx)
    grid_records: List[Dict] = []

    try:
        for item in items:
            img_path: Path = item["path"]
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                rgb_resized = np.asarray(
                    im_rgb.resize((CFG["image_size"], CFG["image_size"]), Image.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                tensor = eval_tf(im_rgb).unsqueeze(0).to(device)

            heatmap, pred_age = cam_engine.generate(tensor, run_cfg, direction=args.direction)
            _, overlay = make_overlay(rgb_resized, heatmap, alpha=args.alpha, cmap_name=args.cmap)

            stem = img_path.stem
            if item["true_age"] is not None:
                err = pred_age - item["true_age"]
                title = (
                    f"{run_id} | Patient {item['patient_id']} ({item['eye']}) | "
                    f"True: {item['true_age']:.0f} yrs | Pred: {pred_age:.1f} yrs (Err: {err:+.1f})"
                )
                header = f"ID {item['patient_id']} ({item['eye']}) — True {item['true_age']:.0f}y"
                sub = f"Pred {pred_age:.1f}y ({err:+.1f}y)"
            else:
                title = f"{run_id} | {stem} | Predicted Age: {pred_age:.1f} yrs"
                header = stem
                sub = f"Pred {pred_age:.1f}y"

            panel_path = out_dir / f"gradcam_{run_id}_{stem}.png"
            save_single_panel(rgb_resized, heatmap, overlay, title, panel_path, cmap_name=args.cmap)
            print(f"  Saved {panel_path}  (pred={pred_age:.2f} yrs)")

            grid_records.append({"rgb": rgb_resized, "overlay": overlay, "header": header, "sub": sub})
    finally:
        cam_engine.remove_hooks()

    if len(grid_records) > 1:
        grid_path = out_dir / f"gradcam_grid_{run_id}.png"
        save_grid_figure(grid_records, grid_path, run_label=run_id, cmap_name=args.cmap)
        print(f"Saved summary grid: {grid_path}")


if __name__ == "__main__":
    main()
