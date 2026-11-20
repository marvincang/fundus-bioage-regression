"""Deterministic fundus FOV circle-cropping and optional mild CLAHE preprocessing.

Produces clean 256x256 RGB fundus images with black borders removed, matching
RETFound's standard color fundus photography (CFP) input distribution.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

from config import CFG

try:
    import cv2  # type: ignore
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def crop_fundus_fov(img_rgb: np.ndarray, threshold: int = 10, pad_ratio: float = 0.02) -> np.ndarray:
    """Remove black background borders around the circular fundus FOV and pad to square."""
    gray = img_rgb.max(axis=2)
    mask = gray > threshold

    # Fallback if image is unusually dark
    if mask.sum() < 0.05 * mask.size:
        mask = gray > 2
    if mask.sum() < 0.05 * mask.size:
        return img_rgb

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]

    h, w = img_rgb.shape[:2]
    pad_y = int((y1 - y0) * pad_ratio)
    pad_x = int((x1 - x0) * pad_ratio)
    y0 = max(0, y0 - pad_y)
    y1 = min(h - 1, y1 + pad_y)
    x0 = max(0, x0 - pad_x)
    x1 = min(w - 1, x1 + pad_x)

    cropped = img_rgb[y0 : y1 + 1, x0 : x1 + 1]
    ch, cw = cropped.shape[:2]

    # Center-pad to square with black so aspect ratio of optic disc & vessels is preserved
    side = max(ch, cw)
    square = np.zeros((side, side, 3), dtype=cropped.dtype)
    top = (side - ch) // 2
    left = (side - cw) // 2
    square[top : top + ch, left : left + cw] = cropped
    return square


def apply_mild_clahe(img_rgb: np.ndarray, clip_limit: float = 1.5, tile_grid: int = 8) -> np.ndarray:
    """Apply mild CLAHE on the L channel in CIELAB space, masking out black border."""
    if not HAS_CV2:
        raise RuntimeError(
            "opencv-python is required for --mode clahe. "
            "Install it with: pip install opencv-python"
        )
    mask = img_rgb.max(axis=2) > 8
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    l_eq = clahe.apply(l_chan)
    # Keep background strictly black to prevent border halo artifacts
    l_out = np.where(mask, l_eq, 0).astype(np.uint8)
    merged = cv2.merge([l_out, a_chan, b_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def _process_one(task: Tuple[Path, Path, int, str, float, int]) -> Tuple[str, bool]:
    src_path, dst_path, size, mode, clip_limit, tile_grid = task
    try:
        with Image.open(src_path) as im:
            im = im.convert("RGB")
            arr = np.array(im)

        square = crop_fundus_fov(arr)
        resized = Image.fromarray(square).resize((size, size), Image.Resampling.BICUBIC)

        if mode == "clahe":
            out_arr = apply_mild_clahe(np.array(resized), clip_limit=clip_limit, tile_grid=tile_grid)
            resized = Image.fromarray(out_arr)

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        resized.save(dst_path, quality=95)
        return src_path.name, True
    except Exception as exc:
        print(f"[WARN] Failed to process {src_path.name}: {exc}")
        return src_path.name, False


def preprocess_directory(
    images_dir: Path,
    out_dir: Path,
    size: int = 256,
    mode: str = "raw",
    clip_limit: float = 1.5,
    tile_grid: int = 8,
    workers: int = 8,
    overwrite: bool = False,
) -> None:
    """Batch-preprocess all JPG/PNG fundus images in images_dir."""
    if mode == "clahe" and not HAS_CV2:
        raise RuntimeError(
            "opencv-python is not installed in this environment. "
            "Install it (`pip install opencv-python`) before running --mode clahe."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    tasks = []
    skipped = 0
    for src in image_paths:
        dst = out_dir / src.name
        if dst.exists() and not overwrite:
            skipped += 1
            continue
        tasks.append((src, dst, size, mode, clip_limit, tile_grid))

    print(
        f"Preprocessing mode='{mode}' | total={len(image_paths)} | "
        f"to_process={len(tasks)} | skipped={skipped} | out={out_dir}"
    )
    if not tasks:
        return

    ok = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _, success in tqdm(ex.map(_process_one, tasks), total=len(tasks), desc=f"Preprocess ({mode})"):
            if success:
                ok += 1

    print(f"Done: {ok}/{len(tasks)} images saved to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess OIA-ODIR fundus images (circle-crop + resize).")
    parser.add_argument("--images-dir", type=str, default=str(Path(CFG["data_dir"]) / "images"))
    parser.add_argument("--out-dir", type=str, default=CFG["processed_raw_dir"])
    parser.add_argument("--size", type=int, default=CFG["preprocess_size"])
    parser.add_argument("--mode", type=str, choices=["raw", "clahe"], default="raw")
    parser.add_argument("--clip-limit", type=float, default=CFG["clahe_clip_limit"])
    parser.add_argument("--tile-grid", type=int, default=CFG["clahe_tile_grid"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess_directory(
        images_dir=Path(args.images_dir),
        out_dir=Path(args.out_dir),
        size=args.size,
        mode=args.mode,
        clip_limit=args.clip_limit,
        tile_grid=args.tile_grid,
        workers=args.workers,
        overwrite=args.overwrite,
    )
