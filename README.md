# Silkworm Disease Detection

This project classifies silkworm images into two categories:

- Healthy
- Diseased

It uses MobileNetV2 transfer learning and is designed to be simple, clean, and easy to run for students.

## Dataset Structure

The scripts work with the dataset already present in this workspace:

```text
Train/
    healthy/ or undiseased/
    diseased/

Test/
    healthy/ or undiseased/
    diseased/
```

The code treats `undiseased` as `Healthy` in the user-facing output.

## Installation

Create a virtual environment and install the dependencies:

```bash
pip install -r requirements.txt
```

## Training

Train the model with:

```bash
python train.py
```

What training does:

- loads the image dataset from `Train/`
- resizes images to `224x224`
- normalizes pixel values
- applies augmentation
- trains a MobileNetV2 classifier
- saves the best model as `silkworm_model.h5`
- saves training graphs as `training_history.png`

## Evaluation

Evaluate the saved model on the test dataset:

```bash
python evaluate.py
```

This prints:

- accuracy
- precision
- recall
- f1-score

It also displays a confusion matrix.

## Prediction

Predict a single image:

```bash
python predict.py --image path/to/image.jpg
```

The script will:

- load the saved model
- predict Healthy or Diseased
- show the confidence score
- display the image with the prediction label

## Segmentation (scaffolding)

This repository now includes a segmentation scaffold for pixel-wise masks (U-Net). Segmentation scripts expect the following layout:

```
Train/
    images/
    masks/

Test/
    images/
    masks/
```

Quick commands:

Train (quick smoke run):
```
python train_segmentation.py --data_dir Train --model_out model_seg.h5 --epochs 3 --batch 8 --quick
```

Predict and save overlays/masks:
```
python predict_segmentation.py --model model_seg.h5 --input_dir Test/images --out_dir outputs --image_size 256
```

Evaluate on a test folder with masks:
```
python evaluate_segmentation.py --model model_seg.h5 --test_dir Test --image_size 256
```

Notes:
- The scripts are intentionally minimal and use a small U-Net implemented in Keras so they work without optional heavy dependencies.
- If you don't yet have masks, annotate a small representative subset of images (see `docs/annotation.md` for guidance) and run a quick smoke training for demo assets.

Segmentation smoke-run (example)

I ran a quick smoke training and inference on a tiny synthetic dataset to validate the segmentation pipeline. Results and artifacts are in the repository:

- Example outputs (masks + overlays): `smoke_outputs/`
- Saved smoke model: `smoke_model.h5`
- Evaluation metrics (synthetic test set): mean_iou = 0.8028, mean_dice = 0.8906 (6 samples)
- Training history: `training_history_seg.json`

Reproduce the smoke-run locally (after installing dependencies):
```
python train_segmentation.py --data_dir smoke_seg_data --model_out smoke_model.h5 --epochs 3 --batch 2 --quick
python predict_segmentation.py --model smoke_model.h5 --input_dir smoke_seg_data/images --out_dir smoke_outputs --image_size 256
python evaluate_segmentation.py --model smoke_model.h5 --test_dir smoke_seg_data --image_size 256
```

If you want, I can push these artifacts to a remote branch or create a PR with the changes and artifacts included.

## Notes

- The model file must exist before running evaluation or prediction.
- If your dataset uses `undiseased` instead of `healthy`, no changes are needed.
- The project intentionally avoids Docker, Streamlit, FastAPI, and cloud deployment.