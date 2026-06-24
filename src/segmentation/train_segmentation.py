import argparse
import json
import os
from glob import glob

import numpy as np
import tensorflow as tf


def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)


def conv_block(x, filters):
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x


def unet(input_shape=(256, 256, 3)):
    inputs = tf.keras.Input(shape=input_shape)

    # Encoder
    c1 = conv_block(inputs, 32)
    p1 = tf.keras.layers.MaxPool2D()(c1)

    c2 = conv_block(p1, 64)
    p2 = tf.keras.layers.MaxPool2D()(c2)

    c3 = conv_block(p2, 128)
    p3 = tf.keras.layers.MaxPool2D()(c3)

    c4 = conv_block(p3, 256)
    p4 = tf.keras.layers.MaxPool2D()(c4)

    c5 = conv_block(p4, 512)

    # Decoder
    u6 = tf.keras.layers.UpSampling2D()(c5)
    u6 = tf.keras.layers.Concatenate()([u6, c4])
    c6 = conv_block(u6, 256)

    u7 = tf.keras.layers.UpSampling2D()(c6)
    u7 = tf.keras.layers.Concatenate()([u7, c3])
    c7 = conv_block(u7, 128)

    u8 = tf.keras.layers.UpSampling2D()(c7)
    u8 = tf.keras.layers.Concatenate()([u8, c2])
    c8 = conv_block(u8, 64)

    u9 = tf.keras.layers.UpSampling2D()(c8)
    u9 = tf.keras.layers.Concatenate()([u9, c1])
    c9 = conv_block(u9, 32)

    outputs = tf.keras.layers.Conv2D(1, 1, activation="sigmoid")(c9)

    model = tf.keras.Model(inputs, outputs)
    return model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/smoke_seg_data", help="Path to training data (expects images/ and masks/ subfolders)")
    p.add_argument("--model_out", default="model_seg.h5", help="Where to save the best model")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--quick", action="store_true", help="Run a very short smoke training (quick validation)")
    return p.parse_args()


def load_image_mask_pair(img_path, mask_path, image_size):
    img = tf.io.read_file(img_path)
    img = tf.image.decode_image(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, [image_size, image_size])

    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_image(mask, channels=1)
    mask = tf.image.convert_image_dtype(mask, tf.float32)
    mask = tf.image.resize(mask, [image_size, image_size], method="nearest")
    # Ensure mask is binary
    mask = tf.where(mask >= 0.5, 1.0, 0.0)

    return img, mask


def augment(img, mask):
    if tf.random.uniform(()) > 0.5:
        img = tf.image.flip_left_right(img)
        mask = tf.image.flip_left_right(mask)
    if tf.random.uniform(()) > 0.5:
        img = tf.image.random_brightness(img, 0.1)
    return img, mask


def make_dataset(image_files, mask_files, image_size, batch, augmentations=True, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((image_files, mask_files))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(image_files))

    def _map(img_p, m_p):
        img, m = load_image_mask_pair(img_p, m_p, image_size)
        if augmentations:
            img, m = augment(img, m)
        return img, m

    ds = ds.map(lambda a, b: tf.py_function(_map, [a, b], [tf.float32, tf.float32]), num_parallel_calls=tf.data.AUTOTUNE)

    def _set_shapes(img, m):
        img.set_shape([image_size, image_size, 3])
        m.set_shape([image_size, image_size, 1])
        return img, m

    ds = ds.map(_set_shapes)
    ds = ds.batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds


def main():
    args = parse_args()
    image_dir = os.path.join(args.data_dir, "images")
    mask_dir = os.path.join(args.data_dir, "masks")

    if not os.path.isdir(image_dir) or not os.path.isdir(mask_dir):
        print("ERROR: Expected structure: <data_dir>/images/ and <data_dir>/masks/. Masks are required for segmentation training.")
        print("If you don't have masks yet, annotate a small set or fall back to the classifier demo in the repo.")
        return

    image_files = sorted(glob(os.path.join(image_dir, "*")))
    mask_files = sorted(glob(os.path.join(mask_dir, "*")))

    # Simple filename-based pairing check
    image_basenames = [os.path.splitext(os.path.basename(p))[0] for p in image_files]
    mask_basenames = [os.path.splitext(os.path.basename(p))[0] for p in mask_files]
    common = sorted(list(set(image_basenames) & set(mask_basenames)))
    if len(common) == 0:
        print("No matching image/mask filenames found. Ensure filenames match between images/ and masks/ (same basename).")
        return

    # Build paired lists in common order
    paired_images = [next(p for p in image_files if os.path.splitext(os.path.basename(p))[0] == name) for name in common]
    paired_masks = [next(p for p in mask_files if os.path.splitext(os.path.basename(p))[0] == name) for name in common]

    # Split train/val
    split = int(len(paired_images) * 0.8)
    train_imgs, val_imgs = paired_images[:split], paired_images[split:]
    train_masks, val_masks = paired_masks[:split], paired_masks[split:]

    if args.quick:
        args.epochs = min(3, args.epochs)
        train_imgs = train_imgs[:16]
        train_masks = train_masks[:16]
        val_imgs = val_imgs[:8]
        val_masks = val_masks[:8]

    train_ds = make_dataset(train_imgs, train_masks, args.image_size, args.batch, augmentations=True)
    val_ds = make_dataset(val_imgs, val_masks, args.image_size, args.batch, augmentations=False)

    model = unet(input_shape=(args.image_size, args.image_size, 3))
    bce = tf.keras.losses.BinaryCrossentropy()

    def combined_loss(y_true, y_pred):
        return bce(y_true, y_pred) + dice_loss(y_true, y_pred)

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss=combined_loss, metrics=[dice_coef])

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(args.model_out, save_best_only=True, monitor="val_loss"),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # Save training history to JSON for reporting
    os.makedirs("outputs", exist_ok=True)
    with open(os.path.join("outputs", "training_history_seg.json"), "w") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f)

    print("Training finished. Best model (by val_loss) saved to", args.model_out)


if __name__ == "__main__":
    main()
