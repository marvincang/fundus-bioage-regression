"""PyTorch Dataset and transforms for bilateral OIA-ODIR retinal age estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) matching RETFound CFP standards."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


class BilateralFundusAgeDataset(Dataset):
    """Loads paired left/right fundus images per patient with age targets and metadata."""

    def __init__(
        self,
        csv_path: str | Path,
        images_dir: str | Path,
        transform: transforms.Compose,
        age_mean: float,
        age_std: float,
        min_age: int = 18,
        max_age: int = 90,
        bin_step: int = 3,
    ) -> None:
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.age_mean = float(age_mean)
        self.age_std = float(age_std)
        self.min_age = int(min_age)
        self.max_age = int(max_age)
        self.bin_step = int(bin_step)
        self.num_classes = (self.max_age - self.min_age) // self.bin_step

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, filename: str) -> torch.Tensor:
        img_path = self.images_dir / str(filename)
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            return self.transform(im)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | int | str]:
        row = self.df.iloc[idx]
        left_img = self._load_image(row["Left-Fundus"])
        right_img = self._load_image(row["Right-Fundus"])

        raw_age = float(row["Patient Age"])
        age_norm = (raw_age - self.age_mean) / self.age_std

        # Ordinal bin index in [0, num_classes - 1]
        age_bin = int((raw_age - self.min_age) // self.bin_step)
        age_bin = max(0, min(self.num_classes - 1, age_bin))

        sample_weight = float(row["sample_weight"]) if "sample_weight" in row else 1.0

        return {
            "patient_id": int(row["ID"]),
            "left_img": left_img,
            "right_img": right_img,
            "raw_age": torch.tensor(raw_age, dtype=torch.float32),
            "age_norm": torch.tensor(age_norm, dtype=torch.float32),
            "age_bin": torch.tensor(age_bin, dtype=torch.long),
            "sample_weight": torch.tensor(sample_weight, dtype=torch.float32),
        }
