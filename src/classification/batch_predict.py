import argparse
import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf


IMAGE_SIZE = (224, 224)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def iter_images(folder: Path):
    for root, _, files in os.walk(folder):
        for f in files:
            if Path(f).suffix.lower() in IMG_EXTS:
                yield Path(root) / f


def load_image(path: Path, size=IMAGE_SIZE):
    img = Image.open(path).convert("RGB")
    img = img.resize(size)
    arr = np.array(img, dtype=np.float32)
    return arr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test_dir", default="Test", help="Path to Test/ folder")
    p.add_argument("--model", default="silkworm_model.h5", help="Saved model path")
    p.add_argument("--output", default="batch_predictions.csv", help="CSV output path")
    args = p.parse_args()

    test_dir = Path(args.test_dir)
    if not test_dir.exists():
        raise SystemExit(f"Test directory not found: {test_dir}")

    print("Loading model:", args.model)
    model = tf.keras.models.load_model(args.model)

    rows = []
    count = 0
    for img_path in iter_images(test_dir):
        try:
            arr = load_image(img_path)
            x = np.expand_dims(arr, 0)
            # model includes Rescaling layer, so feed raw pixels
            prob = float(model.predict(x, verbose=0)[0][0])
            label = "Diseased" if prob >= 0.5 else "Healthy"

            # infer true label from parent folder when available
            true_label = img_path.parent.name
            if true_label == "undiseased":
                true_label = "Healthy"
            elif true_label == "diseased":
                true_label = "Diseased"

            rows.append({
                "filepath": str(img_path),
                "predicted_label": label,
                "confidence": f"{prob*100:.2f}",
                "prob_diseased": f"{prob:.4f}",
                "true_label": true_label,
            })
            count += 1
        except Exception as e:
            print(f"Skipping {img_path}: {e}")

    if count == 0:
        print("No images found under", test_dir)
        return

    out_path = Path(args.output)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "true_label", "predicted_label", "confidence", "prob_diseased"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"Wrote {len(rows)} predictions to: {out_path}")


if __name__ == "__main__":
    main()
import csv
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from train import get_data_directories, resolve_class_names, IMAGE_SIZE, MODEL_PATH


LABELS = {0: "Healthy", 1: "Diseased"}


def iter_images(test_dir: Path):
    exts = ("*.jpg", "*.jpeg", "*.png")
    for ext in exts:
        for p in test_dir.rglob(ext):
            yield p


def load_and_prepare(path: Path):
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, IMAGE_SIZE)
    return img_rgb, np.expand_dims(resized.astype(np.float32), axis=0)


def main():
    train_dir, test_dir = get_data_directories()
    class_names = resolve_class_names(train_dir)

    model_path = Path(MODEL_PATH)
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found at {MODEL_PATH}. Run train.py first.")

    model = tf.keras.models.load_model(model_path)

    out_csv = Path("batch_predictions.csv")
    rows = []

    images = list(iter_images(test_dir))
    if not images:
        print(f"No images found under {test_dir}")
        return

    for img_path in images:
        try:
            _, batch = load_and_prepare(img_path)
            prob = float(model.predict(batch, verbose=0)[0][0])
            predicted = 1 if prob >= 0.5 else 0
            confidence = prob if predicted == 1 else 1.0 - prob
            rows.append([str(img_path), LABELS[predicted], f"{confidence*100:.2f}", f"{prob:.4f}"])
        except Exception as e:
            rows.append([str(img_path), "ERROR", "0.00", str(e)])

    with out_csv.open("w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "predicted_label", "confidence_pct", "raw_probability"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} predictions to: {out_csv}")
    # show first 10 rows
    for r in rows[:10]:
        print(r)


if __name__ == "__main__":
    main()
