import argparse
import os
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="Generate a tiny synthetic dataset for classification demos.")
    p.add_argument("--out_dir", default=".", help="Project root where Train/ and Test/ will be created")
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--train_per_class", type=int, default=80)
    p.add_argument("--test_per_class", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _noise(rng: np.random.Generator, h: int, w: int, strength: float) -> np.ndarray:
    n = rng.normal(loc=0.0, scale=255.0 * strength, size=(h, w, 3)).astype(np.float32)
    return n


def make_healthy(rng: np.random.Generator, size: int) -> np.ndarray:
    h = w = size
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:] = (40, 170, 60)  # green-ish base (RGB)

    # Add a smooth gradient + mild noise.
    grad = np.linspace(0, 25, w, dtype=np.float32)[None, :, None]
    img = img + grad
    img = img + _noise(rng, h, w, strength=0.04)

    # Draw a few bright "silkworm-like" strokes.
    for _ in range(rng.integers(2, 5)):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x2, y2 = int(rng.integers(0, w)), int(rng.integers(0, h))
        thickness = int(rng.integers(3, 8))
        color = (230, 230, 220)
        cv2.line(img, (x1, y1), (x2, y2), color=color, thickness=thickness, lineType=cv2.LINE_AA)

    return np.clip(img, 0, 255).astype(np.uint8)


def make_diseased(rng: np.random.Generator, size: int) -> np.ndarray:
    h = w = size
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:] = (165, 120, 70)  # brown-ish base (RGB)

    # Add stronger noise and dark spots.
    img = img + _noise(rng, h, w, strength=0.06)

    for _ in range(rng.integers(6, 12)):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.integers(size // 25, size // 10))
        color = (60, 40, 30)
        cv2.circle(img, (cx, cy), r, color=color, thickness=-1, lineType=cv2.LINE_AA)

    # Add a few pale strokes too (still looks like the object exists).
    for _ in range(rng.integers(1, 4)):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x2, y2 = int(rng.integers(0, w)), int(rng.integers(0, h))
        thickness = int(rng.integers(3, 8))
        color = (220, 210, 200)
        cv2.line(img, (x1, y1), (x2, y2), color=color, thickness=thickness, lineType=cv2.LINE_AA)

    return np.clip(img, 0, 255).astype(np.uint8)


def write_images(out_dir: Path, label: str, n: int, size: int, make_fn, rng: np.random.Generator):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img_rgb = make_fn(rng, size)
        # cv2.imwrite expects BGR
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_dir / f"{label}_{i:04d}.jpg"), img_bgr)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    root = Path(args.out_dir)
    train_healthy = root / "Train" / "healthy"
    train_diseased = root / "Train" / "diseased"
    test_healthy = root / "Test" / "healthy"
    test_diseased = root / "Test" / "diseased"

    for p in [train_healthy, train_diseased, test_healthy, test_diseased]:
        os.makedirs(p, exist_ok=True)

    write_images(train_healthy, "healthy", args.train_per_class, args.image_size, make_healthy, rng)
    write_images(train_diseased, "diseased", args.train_per_class, args.image_size, make_diseased, rng)
    write_images(test_healthy, "healthy", args.test_per_class, args.image_size, make_healthy, rng)
    write_images(test_diseased, "diseased", args.test_per_class, args.image_size, make_diseased, rng)

    print("Wrote synthetic classification dataset:")
    print(" -", train_healthy)
    print(" -", train_diseased)
    print(" -", test_healthy)
    print(" -", test_diseased)


if __name__ == "__main__":
    main()

