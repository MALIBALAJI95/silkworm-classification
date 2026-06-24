import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from train import MODEL_PATH, get_data_directories


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
LABELS = {0: "Healthy", 1: "Diseased"}


def iter_images(folder: Path):
    for root, _, files in os.walk(folder):
        for f in files:
            if Path(f).suffix.lower() in IMG_EXTS:
                yield Path(root) / f


def load_and_prepare(path: Path, image_size: tuple[int, int]):
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, image_size)
    # Model has internal Rescaling, so feed raw 0-255 RGB as float32.
    return np.expand_dims(resized.astype(np.float32), axis=0)


def infer_true_label_from_path(img_path: Path) -> str:
    # Works when data is organized as Test/<class_name>/image.jpg
    parent = img_path.parent.name.lower()
    if parent == "undiseased" or parent == "healthy":
        return "Healthy"
    if parent == "diseased":
        return "Diseased"
    return ""


def parse_args():
    p = argparse.ArgumentParser(description="Batch predict images under a folder and write CSV.")
    p.add_argument("--input_dir", default=None, help="Folder containing images (recursively). If omitted, resolves from data folder.")
    p.add_argument("--model", default=str(MODEL_PATH), help="Saved model path (.h5).")
    p.add_argument("--output", default="batch_predictions.csv", help="CSV output path.")
    p.add_argument("--image_size", type=int, default=224, help="Square image size expected by model (default: 224).")
    return p.parse_args()


def main():
    args = parse_args()
    if args.input_dir:
        input_dir = Path(args.input_dir)
    else:
        try:
            _, input_dir = get_data_directories()
        except FileNotFoundError:
            input_dir = Path("Test")

    if not input_dir.exists():
        raise SystemExit(f"Input directory not found: {input_dir}")

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")

    print("Loading model:", model_path)
    model = tf.keras.models.load_model(model_path)

    image_size = (args.image_size, args.image_size)
    images = list(iter_images(input_dir))
    if not images:
        print("No images found under:", input_dir)
        return

    rows: list[dict[str, str]] = []
    for img_path in images:
        try:
            x = load_and_prepare(img_path, image_size=image_size)
            prob = float(model.predict(x, verbose=0)[0][0])
            pred = 1 if prob >= 0.5 else 0
            confidence = prob if pred == 1 else 1.0 - prob
            rows.append(
                {
                    "filepath": str(img_path),
                    "true_label": infer_true_label_from_path(img_path),
                    "predicted_label": LABELS[pred],
                    "confidence_pct": f"{confidence * 100:.2f}",
                    "prob_diseased": f"{prob:.4f}",
                }
            )
        except Exception as e:
            rows.append(
                {
                    "filepath": str(img_path),
                    "true_label": infer_true_label_from_path(img_path),
                    "predicted_label": "ERROR",
                    "confidence_pct": "0.00",
                    "prob_diseased": str(e),
                }
            )

    out_path = Path(args.output)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filepath", "true_label", "predicted_label", "confidence_pct", "prob_diseased"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} predictions to: {out_path}")
    for r in rows[:10]:
        print(r)


if __name__ == "__main__":
    main()
