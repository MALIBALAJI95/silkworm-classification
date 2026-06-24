# Silkworm Disease Detection

This project classifies silkworm images into two categories:

- **Healthy** (or undiseased)
- **Diseased**

It uses a MobileNetV2 transfer learning model and is designed to be simple, clean, and easy to run locally. It also includes a U-Net segmentation scaffold for pixel-wise disease region localization.

## Project Structure

The project has been restructured and cleaned up for GitHub:

```text
testing/
├── data/
│   ├── Train/                  # Real training dataset
│   │   ├── diseased/           # Diseased silkworm images
│   │   └── undiseased/         # Healthy silkworm images
│   ├── Test/                   # Real testing dataset
│   │   ├── diseased/
│   │   └── undiseased/
│   └── smoke_seg_data/         # Smoke dataset for segmentation
│       ├── images/
│       └── masks/
├── src/
│   ├── classification/
│   │   ├── train.py            # Train MobileNetV2 classifier
│   │   ├── evaluate.py         # Evaluate classifier + save reports
│   │   ├── predict.py          # Single image prediction
│   │   └── batch_predict.py    # Batch CSV predictions
│   └── segmentation/
│       ├── train_segmentation.py     # Train U-Net segmentation
│       ├── evaluate_segmentation.py  # Evaluate segmentation metrics
│       └── predict_segmentation.py   # Run segmentation inference
├── models/
│   ├── silkworm_model.h5       # Saved classification model (~90% accuracy)
│   └── smoke_model.h5          # Saved segmentation smoke model
├── outputs/                    # Output plots and segmentation masks
├── reports/                    # Classification evaluation metrics and plots
├── docs/
│   └── annotation.md           # Mask annotation guide
├── tests/
│   └── test_segmentation_smoke.py
├── pytest.ini                  # Pytest configuration
└── requirements.txt            # Project dependencies
```

---

## Installation

Create a virtual environment and install the dependencies:

```bash
py -3.11 -m venv .venv311
.venv311\Scripts\activate
pip install -r requirements.txt
```

---

## Classification Pipeline

The classification model uses a MobileNetV2 architecture with transfer learning.

### 1. Training
By default, the training script automatically detects the real dataset inside the `data/` folder:

```bash
python src/classification/train.py --epochs 8
```

What training does:
- Loads the image dataset from `data/Train/`
- Applies data augmentation (flips, rotations, zooms)
- Trains the classifier, saving the best model to `models/silkworm_model.h5`
- Saves the training accuracy/loss curves to `outputs/training_history.png`

### 2. Evaluation
Evaluate the model on the test dataset:

```bash
python src/classification/evaluate.py
```

This runs evaluation on `data/Test` and prints:
- Accuracy, Precision, Recall, and F1-score
- Generates a confusion matrix plot at `reports/classification/confusion_matrix.png`
- Saves full metrics JSON to `reports/classification/metrics.json`

### 3. Single Image Prediction
Predict the health status of a single image:

```bash
python src/classification/predict.py --image data/Test/diseased/_5_1610769.jpg
```

### 4. Batch Prediction
Run predictions on a folder and save results to a CSV file:

```bash
python src/classification/batch_predict.py --output outputs/batch_predictions.csv
```

---

## Segmentation Scaffold (U-Net)

A segmentation pipeline is included to localize disease regions on the silkworms.

### 1. Train Segmentation Model
Run a quick smoke training on the demo segmentation dataset:

```bash
python src/segmentation/train_segmentation.py --epochs 3 --batch 2 --quick
```

This saves the best segmentation model to `model_seg.h5` and training history to `outputs/training_history_seg.json`.

### 2. Evaluate Segmentation
Evaluate the segmentation model's Mean IoU (Jaccard) and Dice coefficient:

```bash
python src/segmentation/evaluate_segmentation.py --model models/smoke_model.h5
```

### 3. Predict & Save Masks/Overlays
Run prediction on the test images to output masks and overlay visualizations:

```bash
python src/segmentation/predict_segmentation.py --model models/smoke_model.h5
```

Outputs will be saved in `outputs/smoke_outputs/`.

---

## Testing

Run unit and integration smoke tests:

```bash
pytest -q
```