import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from train import MODEL_PATH


LABELS = {0: "Healthy", 1: "Diseased"}


def load_image(image_path: str, image_size: tuple[int, int]):
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, image_size)
    return image_rgb, np.expand_dims(resized.astype(np.float32), axis=0)


def predict_image(model, image_batch):
    probability = float(model.predict(image_batch, verbose=0)[0][0])
    predicted_class = 1 if probability >= 0.5 else 0
    confidence = probability if predicted_class == 1 else 1.0 - probability
    return predicted_class, confidence, probability


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict silkworm health from an image.")
    parser.add_argument("--image", required=True, help="Path to the image file")
    parser.add_argument("--model", default=str(MODEL_PATH), help="Path to saved model (.h5)")
    parser.add_argument("--image_size", type=int, default=224, help="Square image size expected by model (default: 224)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Train first (e.g. python src/classification/train.py)."
        )

    model = tf.keras.models.load_model(model_path)
    image_size = (args.image_size, args.image_size)
    original_image, image_batch = load_image(args.image, image_size=image_size)
    predicted_class, confidence, raw_probability = predict_image(model, image_batch)

    label = LABELS[predicted_class]
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print(f"Raw diseased probability: {raw_probability:.4f}")

    plt.figure(figsize=(8, 6))
    plt.imshow(original_image)
    plt.axis("off")
    plt.title(f"{label} ({confidence * 100:.2f}% confidence)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()