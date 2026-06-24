import json
import os
from glob import glob

import numpy as np
import tensorflow as tf
from sklearn.metrics import jaccard_score


def load_mask(path, image_size):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=1)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, [image_size, image_size], method="nearest")
    img = tf.where(img >= 0.5, 1.0, 0.0)
    return img.numpy().astype(np.uint8).reshape(-1)


def main(model_path, test_dir, image_size=256):
    image_dir = os.path.join(test_dir, "images")
    mask_dir = os.path.join(test_dir, "masks")
    if not os.path.isdir(image_dir) or not os.path.isdir(mask_dir):
        raise SystemExit("Expected test_dir with images/ and masks/")

    image_files = sorted(glob(os.path.join(image_dir, "*")))
    mask_files = sorted(glob(os.path.join(mask_dir, "*")))
    image_basenames = [os.path.splitext(os.path.basename(p))[0] for p in image_files]
    mask_basenames = [os.path.splitext(os.path.basename(p))[0] for p in mask_files]
    common = sorted(list(set(image_basenames) & set(mask_basenames)))
    paired_images = [next(p for p in image_files if os.path.splitext(os.path.basename(p))[0] == name) for name in common]
    paired_masks = [next(p for p in mask_files if os.path.splitext(os.path.basename(p))[0] == name) for name in common]

    model = tf.keras.models.load_model(model_path, compile=False)

    ious = []
    dices = []
    for img_p, m_p in zip(paired_images, paired_masks):
        img = tf.io.read_file(img_p)
        img = tf.image.decode_image(img, channels=3)
        img = tf.image.convert_image_dtype(img, tf.float32)
        orig_shape = tf.shape(img)[:2].numpy()
        img_resized = tf.image.resize(img, [image_size, image_size]).numpy()
        inp = np.expand_dims(img_resized, 0)
        pred = model.predict(inp)[0, :, :, 0]
        pred_bin = (pred >= 0.5).astype(np.uint8).reshape(-1)
        true_bin = load_mask(m_p, image_size)
        # IoU (Jaccard)
        try:
            iou = jaccard_score(true_bin, pred_bin, average="binary")
        except Exception:
            # fallback if all-zero masks
            iou = float(np.nan)
        intersection = np.sum(true_bin * pred_bin)
        dice = (2 * intersection) / (np.sum(true_bin) + np.sum(pred_bin) + 1e-6)
        ious.append(float(iou))
        dices.append(float(dice))

    metrics = {
        "mean_iou": float(np.nanmean(ious)),
        "mean_dice": float(np.nanmean(dices)),
        "count": len(ious),
    }
    os.makedirs("outputs", exist_ok=True)
    with open(os.path.join("outputs", "metrics_seg.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(metrics)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--test_dir", default="data/smoke_seg_data", help="Path to test data containing images/ and masks/")
    p.add_argument("--image_size", type=int, default=256)
    args = p.parse_args()
    main(args.model, args.test_dir, args.image_size)
