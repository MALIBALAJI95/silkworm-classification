import argparse
import os
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Generate a tiny synthetic dataset for segmentation demos.")
    p.add_argument("--out_dir", default=".", help="Project root where Train/ and Test/ will be created")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--train_count", type=int, default=40)
    p.add_argument("--test_count", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def make_sample(rng: np.random.Generator, size: int) -> tuple[np.ndarray, np.ndarray]:
    h = w = size

    # Background: low-contrast texture.
    base = rng.normal(loc=120.0, scale=18.0, size=(h, w, 3)).astype(np.float32)
    base = np.clip(base, 0, 255).astype(np.uint8)

    # Mask: one filled ellipse.
    mask = np.zeros((h, w), dtype=np.uint8)
    cx = int(rng.integers(w * 0.3, w * 0.7))
    cy = int(rng.integers(h * 0.3, h * 0.7))
    ax = int(rng.integers(w * 0.12, w * 0.28))
    ay = int(rng.integers(h * 0.10, h * 0.25))
    angle = float(rng.integers(0, 180))
    cv2.ellipse(mask, (cx, cy), (ax, ay), angle, 0, 360, color=255, thickness=-1, lineType=cv2.LINE_AA)

    # Foreground region: brighten + add a bit of color, so segmentation has a signal.
    img = base.copy()
    fg = mask.astype(bool)
    img[fg, 1] = np.clip(img[fg, 1].astype(np.int16) + 35, 0, 255).astype(np.uint8)  # green channel
    img[fg, 0] = np.clip(img[fg, 0].astype(np.int16) + 10, 0, 255).astype(np.uint8)

    # Add mild blur sometimes.
    if float(rng.random()) < 0.35:
        k = int(rng.integers(3, 7))
        if k % 2 == 0:
            k += 1
        img = cv2.GaussianBlur(img, (k, k), 0)

    return img, mask


def write_split(root: Path, split_name: str, count: int, size: int, rng: np.random.Generator):
    img_dir = root / split_name / "images"
    mask_dir = root / split_name / "masks"
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    for i in range(count):
        img, mask = make_sample(rng, size)
        cv2.imwrite(str(img_dir / f"{i:04d}.jpg"), img)
        cv2.imwrite(str(mask_dir / f"{i:04d}.png"), mask)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    root = Path(args.out_dir)

    write_split(root, "Train", args.train_count, args.image_size, rng)
    write_split(root, "Test", args.test_count, args.image_size, rng)

    print("Wrote synthetic segmentation dataset:")
    print(" -", root / "Train" / "images")
    print(" -", root / "Train" / "masks")
    print(" -", root / "Test" / "images")
    print(" -", root / "Test" / "masks")


if __name__ == "__main__":
    main()

