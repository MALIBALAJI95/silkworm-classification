import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models


IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
EPOCHS = 8
MODEL_PATH = Path("models") / "silkworm_model.h5"
TRAIN_DIR = Path("Train")


def parse_args():
    p = argparse.ArgumentParser(description="Train a MobileNetV2 classifier (Healthy vs Diseased).")
    p.add_argument(
        "--data_dir",
        default=None,
        help="Dataset root. Supports Train/Test (capital) or train/test (lowercase). If omitted, auto-detects.",
    )
    p.add_argument("--image_size", type=int, default=224, help="Square image size (default: 224)")
    p.add_argument("--batch", type=int, default=BATCH_SIZE)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--model_out", default=str(MODEL_PATH), help="Where to save best model (.h5)")
    p.add_argument(
        "--use_class_weights",
        action="store_true",
        help="Compute class weights from folder counts (helps imbalanced datasets).",
    )
    p.add_argument(
        "--fine_tune",
        action="store_true",
        help="After initial training, unfreeze top layers of MobileNetV2 and fine-tune with lower LR.",
    )
    p.add_argument(
        "--fine_tune_layers",
        type=int,
        default=40,
        help="How many top layers to unfreeze during fine-tuning (default: 40).",
    )
    return p.parse_args()


def find_dataset_directory(data_dir: str | None = None) -> Path:
    if data_dir:
        return Path(data_dir)

    candidates = [Path("data"), Path("dataset")]
    for base in candidates:
        if base.exists():
            subdirs = {d.name.lower(): d for d in base.iterdir() if d.is_dir()}
            if "train" in subdirs and "test" in subdirs:
                return base

    # Fallback to current directory
    subdirs = {d.name.lower(): d for d in Path(".").iterdir() if d.is_dir()}
    if "train" in subdirs and "test" in subdirs:
        return Path(".")

    raise FileNotFoundError(
        "Could not find a dataset folder. Expected data/, dataset/, or current directory containing train/test (case-insensitive)."
    )


def get_data_directories(data_dir: str | None = None) -> tuple[Path, Path]:
    base = find_dataset_directory(data_dir)
    subdirs = {d.name.lower(): d for d in base.iterdir() if d.is_dir()}
    train_dir = subdirs.get("train", base / "train")
    test_dir = subdirs.get("test", base / "test")
    return train_dir, test_dir


def resolve_class_names(train_dir: Path) -> list[str]:
    available = {item.name.lower(): item.name for item in train_dir.iterdir() if item.is_dir()}
    if "healthy" in available and "diseased" in available:
        return [available["healthy"], available["diseased"]]
    if "undiseased" in available and "diseased" in available:
        return [available["undiseased"], available["diseased"]]
    return sorted(item.name for item in train_dir.iterdir() if item.is_dir())


def validate_binary_classes(train_dir: Path, class_names: list[str]) -> None:
    if len(class_names) != 2:
        raise SystemExit(
            f"Expected exactly 2 class folders for binary classification, found {len(class_names)}: {class_names}\n"
            f"Train dir: {train_dir}"
        )

    for c in class_names:
        class_dir = train_dir / c
        if not class_dir.exists():
            raise SystemExit(f"Missing class directory: {class_dir}")
        has_files = any(p.is_file() for p in class_dir.rglob("*"))
        if not has_files:
            raise SystemExit(f"No files found under class directory: {class_dir}")


def compute_class_weights_from_folders(train_dir: Path, class_names: list[str]) -> dict[int, float]:
    counts: list[int] = []
    for c in class_names:
        class_dir = train_dir / c
        n = sum(1 for p in class_dir.rglob("*") if p.is_file())
        counts.append(int(n))

    total = float(sum(counts))
    if total <= 0:
        return {0: 1.0, 1: 1.0}

    # Standard inverse-frequency weights: weight_i = total / (num_classes * count_i)
    num_classes = 2.0
    weights = {}
    for i, c in enumerate(counts):
        weights[i] = float(total / (num_classes * max(1.0, float(c))))
    return weights


def build_datasets(train_dir: Path, image_size: tuple[int, int], batch_size: int):
    class_names = resolve_class_names(train_dir)
    validate_binary_classes(train_dir, class_names)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="binary",
        class_names=class_names,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="binary",
        class_names=class_names,
    )

    return train_ds, val_ds, train_ds.class_names


def prepare_for_training(dataset):
    return dataset.cache().prefetch(buffer_size=tf.data.AUTOTUNE)


def build_model(image_size: tuple[int, int]) -> tuple[tf.keras.Model, tf.keras.Model]:
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=image_size + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=image_size + (3,))
    x = data_augmentation(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs, name="silkworm_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def plot_history(history: tf.keras.callbacks.History, out_path: Path) -> None:
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])

    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Training Accuracy")
    plt.plot(epochs_range, val_acc, label="Validation Accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss")
    plt.plot(epochs_range, val_loss, label="Validation Loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    image_size = (args.image_size, args.image_size)
    train_dir, _ = get_data_directories(args.data_dir)
    train_ds, val_ds, class_names = build_datasets(train_dir, image_size=image_size, batch_size=args.batch)

    print(f"Train dir: {train_dir}")
    print(f"Class order (label 0 then 1): {class_names}")
    print("User-facing mapping: diseased -> Diseased, undiseased -> Healthy")

    train_ds = prepare_for_training(train_ds)
    val_ds = prepare_for_training(val_ds)

    model, base_model = build_model(image_size=image_size)
    model.summary()

    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(model_out), monitor="val_loss", save_best_only=True, verbose=1),
    ]

    class_weight = None
    if args.use_class_weights:
        class_weight = compute_class_weights_from_folders(train_dir, list(class_names))
        print("Using class_weight:", class_weight)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight,
    )

    if args.fine_tune:
        # Unfreeze top layers and fine-tune with a lower learning rate.
        base_model.trainable = True
        unfreeze_n = max(1, int(args.fine_tune_layers))
        for layer in base_model.layers[:-unfreeze_n]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        print(f"Fine-tuning: unfreezing top {unfreeze_n} layers of MobileNetV2 with lr=1e-5")
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=max(1, args.epochs // 2),
            callbacks=callbacks,
            class_weight=class_weight,
        )

    if not model_out.exists():
        model.save(model_out)

    plot_history(history, Path("outputs") / "training_history.png")
    print(f"Best model saved to: {model_out}")
    print("Training history saved to: outputs/training_history.png")


if __name__ == "__main__":
    main()