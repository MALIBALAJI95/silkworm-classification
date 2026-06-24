import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

from train import MODEL_PATH, get_data_directories, resolve_class_names


LABEL_TO_NAME = {0: "Healthy", 1: "Diseased"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def count_images_per_class(data_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not data_dir.exists():
        return counts
    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        n = sum(1 for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
        counts[class_dir.name] = n
    return counts


def dataset_summary(data_dir: str | None) -> dict:
    if not data_dir:
        return {}
    base = Path(data_dir)
    train_dir, test_dir = get_data_directories(data_dir)
    return {
        "data_dir": str(base),
        "train_dir": str(train_dir),
        "test_dir": str(test_dir),
        "train_counts": count_images_per_class(train_dir),
        "test_counts": count_images_per_class(test_dir),
    }


def load_test_dataset(test_dir: Path, image_size: tuple[int, int], batch_size: int):
    class_names = resolve_class_names(test_dir)
    return tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="binary",
        shuffle=False,
        class_names=class_names,
    )


def prepare_dataset(dataset):
    return dataset.cache().prefetch(buffer_size=tf.data.AUTOTUNE)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate classifier and save metrics.")
    p.add_argument(
        "--data_dir",
        default=None,
        help="Dataset root. Supports Train/Test (capital) or train/test (lowercase). If omitted, auto-detects.",
    )
    p.add_argument("--test_dir", default=None, help="Override test directory (expects class subfolders).")
    p.add_argument("--model", default=str(MODEL_PATH), help="Path to saved model (.h5)")
    p.add_argument("--image_size", type=int, default=224, help="Square image size (default: 224)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--out_dir", default="reports/classification", help="Where to write metrics and confusion matrix")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    image_size = (args.image_size, args.image_size)

    if args.test_dir:
        test_dir = Path(args.test_dir)
    else:
        _, test_dir = get_data_directories(args.data_dir)

    model_path = Path(args.model)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Train first (e.g. python src/classification/train.py)."
        )

    model = tf.keras.models.load_model(model_path)
    test_ds = prepare_dataset(load_test_dataset(test_dir, image_size=image_size, batch_size=args.batch))

    y_true = []
    y_prob = []

    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0).ravel()
        y_prob.extend(predictions.tolist())
        y_true.extend(labels.numpy().ravel().astype(int).tolist())

    y_pred = [1 if prob >= 0.5 else 0 for prob in y_prob]

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=[LABEL_TO_NAME[0], LABEL_TO_NAME[1]],
            zero_division=0,
        )
    )

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Healthy", "Diseased"])
    plt.yticks(tick_marks, ["Healthy", "Diseased"])

    threshold = cm.max() / 2.0 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()

    cm_path = out_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=250, bbox_inches="tight")
    plt.close()

    metrics = {
        "dataset": dataset_summary(args.data_dir),
        "model": str(model_path),
        "test_dir": str(test_dir),
        "image_size": int(args.image_size),
        "batch": int(args.batch),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_png": str(cm_path),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=[LABEL_TO_NAME[0], LABEL_TO_NAME[1]],
            zero_division=0,
            output_dict=True,
        ),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved: {out_dir / 'metrics.json'}")
    print(f"Saved: {cm_path}")


if __name__ == "__main__":
    main()