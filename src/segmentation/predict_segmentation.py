import argparse
import os
from glob import glob

import cv2
import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to trained segmentation model (.h5)")
    p.add_argument("--image", help="Single image to predict")
    p.add_argument("--input_dir", default="data/smoke_seg_data/images", help="Directory of images to predict")
    p.add_argument("--out_dir", default="outputs/smoke_outputs", help="Where to write predicted masks and overlays")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--threshold", type=float, default=0.5)
    return p.parse_args()


def overlay_mask(image, mask, alpha=0.5):
    color_mask = np.zeros_like(image)
    color_mask[:, :, 2] = (mask * 255).astype(np.uint8)  # red channel
    overlay = cv2.addWeighted(image, 1 - alpha, color_mask, alpha, 0)
    return overlay


def predict_image(model, image_path, image_size, threshold):
    img = cv2.imread(image_path)
    orig = img.copy()
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (image_size, image_size))
    img_resized = img_resized.astype("float32") / 255.0
    inp = np.expand_dims(img_resized, 0)
    pred = model.predict(inp)[0, :, :, 0]
    pred_mask = (pred >= threshold).astype(np.uint8)
    pred_mask_resized = cv2.resize(pred_mask, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_NEAREST)
    overlay = overlay_mask(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB), pred_mask_resized)
    return pred_mask_resized, overlay


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    model = tf.keras.models.load_model(args.model, compile=False)

    paths = []
    if args.image:
        paths = [args.image]
    elif args.input_dir:
        paths = sorted(glob(os.path.join(args.input_dir, "*")))
    else:
        raise SystemExit("Provide --image or --input_dir")

    for p in paths:
        mask, overlay = predict_image(model, p, args.image_size, args.threshold)
        base = os.path.splitext(os.path.basename(p))[0]
        mask_path = os.path.join(args.out_dir, base + "_mask.png")
        overlay_path = os.path.join(args.out_dir, base + "_overlay.png")
        cv2.imwrite(mask_path, mask * 255)
        plt.imsave(overlay_path, overlay.astype(np.uint8))
        print("Saved:", mask_path, overlay_path)


if __name__ == "__main__":
    main()
