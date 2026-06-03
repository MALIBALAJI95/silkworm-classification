from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

from train import IMAGE_SIZE, MODEL_PATH, get_data_directories, resolve_class_names


LABEL_TO_NAME = {0: "Healthy", 1: "Diseased"}


def load_test_dataset(test_dir: Path):
    class_names = resolve_class_names(test_dir)
    return tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMAGE_SIZE,
        batch_size=32,
        label_mode="binary",
        shuffle=False,
        class_names=class_names,
    )


def prepare_dataset(dataset):
    return dataset.cache().prefetch(buffer_size=tf.data.AUTOTUNE)


def main() -> None:
    _, test_dir = get_data_directories()
    model_path = Path(MODEL_PATH)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {MODEL_PATH}. Run train.py first."
        )

    model = tf.keras.models.load_model(model_path)
    test_ds = prepare_dataset(load_test_dataset(test_dir))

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
    plt.show()


if __name__ == "__main__":
    main()