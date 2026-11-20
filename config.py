from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

CFG = {
    # Paths
    "raw_odir_dir": str(PROJECT_ROOT / "OIA-ODIR"),
    "data_dir": str(PROJECT_ROOT / "data"),
    "annotations_csv": str(PROJECT_ROOT / "data" / "annotations.csv"),
    "processed_raw_dir": str(PROJECT_ROOT / "data" / "processed" / "raw"),
    "processed_clahe_dir": str(PROJECT_ROOT / "data" / "processed" / "clahe"),
    "splits_dir": str(PROJECT_ROOT / "data" / "splits"),
    "baseline_weights": str(PROJECT_ROOT / "RETFound_mae_natureCFP.pth"),
    "save_dir": str(PROJECT_ROOT / "checkpoints"),
    "logs_dir": str(PROJECT_ROOT / "logs"),
    "results_dir": str(PROJECT_ROOT / "results"),

    # Cohort & Evaluation Age Brackets (for stratified splitting & reporting)
    "min_age": 18,
    "max_age": 90,
    "eval_bins": [0, 40, 50, 60, 70, 120],
    "eval_labels": ["<40", "40-49", "50-59", "60-69", "70+"],
    "tail_young_max": 40,   # < 40
    "tail_old_min": 70,     # >= 70

    # Splits
    "split_seed": 42,
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "test_ratio": 0.15,

    # Preprocessing & Image Size
    "preprocess_size": 256,
    "image_size": 224,
    "clahe_clip_limit": 1.5,
    "clahe_tile_grid": 8,

    # Model Architecture (RETFound ViT-Large)
    "model_name": "vit_large_patch16_224",
    "embed_dim": 1024,
    "proj_dim": 256,
    "dropout": 0.2,
    "unfreeze_from_block": 12,  # Unfreeze blocks 12..23 + fc_norm

    # Loss Hyperparameters
    "smooth_l1_beta_years": 2.0,  # Divided by train AGE_STD at runtime
    "freq_weight_alpha": 0.35,    # w_i = 1 / count_i^alpha (normalized to mean 1.0)
    "coral_bin_step": 3,          # 3-year uniform bins over [18, 90] -> 24 classes (23 thresholds)
    "focal_gamma": 1.0,           # Conservative default for Focal-CORAL

    # Optimization
    "backbone_lr": 5e-5,
    "head_lr": 1e-4,
    "weight_decay": 0.05,
    "eta_min": 5e-6,
    "num_epochs": 25,
    "early_stopping_patience": 25,
    "batch_size": 8,              # 8 patients = 16 eyes per forward pass (bilateral doubling)
    "num_workers": 4,
    "seeds": [14, 25, 42],
}
