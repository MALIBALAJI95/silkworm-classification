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
MODEL_PATH = "silkworm_model.h5"
TRAIN_DIR = Path("Train")


def find_dataset_directory() -> Path:
    candidates = [Path("dataset"), Path(".")]
    for base in candidates:
        train_dir = base / "train"
        test_dir = base / "test"
        if train_dir.exists() and test_dir.exists():
            return base

    if TRAIN_DIR.exists():
        return Path(".")

    raise FileNotFoundError(
        "Could not find a dataset folder. Expected either dataset/train and dataset/test or Train and Test."
    )


def get_data_directories() -> tuple[Path, Path]:
    base = find_dataset_directory()
    if (base / "train").exists() and (base / "test").exists():
        return base / "train", base / "test"
    return Path("Train"), Path("Test")


def resolve_class_names(train_dir: Path) -> list[str]:
    available = {item.name.lower(): item.name for item in train_dir.iterdir() if item.is_dir()}
    if "healthy" in available and "diseased" in available:
        return [available["healthy"], available["diseased"]]
    if "undiseased" in available and "diseased" in available:
        return [available["undiseased"], available["diseased"]]
    return sorted(item.name for item in train_dir.iterdir() if item.is_dir())


def build_datasets(train_dir: Path):
    class_names = resolve_class_names(train_dir)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        class_names=class_names,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        class_names=class_names,
    )

    return train_ds, val_ds, train_ds.class_names


def prepare_for_training(dataset):
    return dataset.cache().prefetch(buffer_size=tf.data.AUTOTUNE)


def build_model() -> tf.keras.Model:
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMAGE_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=IMAGE_SIZE + (3,))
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
    return model


def plot_history(history: tf.keras.callbacks.History) -> None:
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
    plt.savefig("training_history.png", dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    train_dir, _ = get_data_directories()
    train_ds, val_ds, class_names = build_datasets(train_dir)

    print(f"Class order: {class_names}")
    print("Mapping: diseased -> Diseased, undiseased -> Healthy")

    train_ds = prepare_for_training(train_ds)
    val_ds = prepare_for_training(val_ds)

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    if not os.path.exists(MODEL_PATH):
        model.save(MODEL_PATH)

    plot_history(history)
    print(f"Best model saved to: {MODEL_PATH}")
    print("Training history saved to: training_history.png")


if __name__ == "__main__":
    main()