# Mentor Overview — Silkworm Disease Detection

## Project Summary

This project detects silkworm health from images using two complementary approaches:

| Task | Model | Purpose |
|------|-------|---------|
| **Classification** | MobileNetV2 (transfer learning) | Predict **Healthy** vs **Diseased** from a single image |
| **Segmentation** | U-Net (Keras) | Pixel-wise masks to locate affected regions (scaffold) |

The codebase is designed to be simple, educational, and easy to run locally without Docker, Streamlit, or cloud deployment.

---

## What Was Built / Improved

### Classification pipeline
- **Hardened training** ([`src/classification/train.py`](src/classification/train.py)):
  - CLI flags: `--data_dir`, `--model_out`, `--use_class_weights`, `--fine_tune`
  - Validates binary class folders and saves model to `models/silkworm_model.h5`
  - Automatic case-insensitive dataset resolution prioritizing `data/` or `dataset/` folder.
- **Prediction** ([`src/classification/predict.py`](src/classification/predict.py)): supports `--model`, `--image_size`
- **Evaluation** ([`src/classification/evaluate.py`](src/classification/evaluate.py)): saves metrics JSON + confusion matrix PNG to `reports/classification/`
- **Batch prediction** ([`src/classification/batch_predict.py`](src/classification/batch_predict.py)): dynamically resolves input directories and writes predictions to CSV.

### Segmentation pipeline (scaffold)
- Training, prediction, and evaluation under [`src/segmentation/`](src/segmentation/)
- Lightweight U-Net with BCE + Dice loss
- Quick smoke mode (`--quick`) for fast demos
- Defaults updated to use `data/smoke_seg_data` out-of-the-box.

### Testing and demo data
- [`pytest.ini`](pytest.ini): runs only project tests, ignores unrelated environments
- [`scripts/make_synthetic_classification_data.py`](scripts/make_synthetic_classification_data.py): generates demo classification dataset (if needed)
- [`scripts/make_synthetic_segmentation_data.py`](scripts/make_synthetic_segmentation_data.py): generates demo segmentation dataset (if needed)

---

## Environment

| Component | Version |
|-----------|---------|
| Python | 3.11 |
| TensorFlow | 2.21.0 |
| Virtual environment | `.venv311` |

Dependencies: `tensorflow`, `opencv-python`, `numpy`, `matplotlib`, `scikit-learn` (see [`requirements.txt`](requirements.txt))

---

## Current Data Status

**The real silkworm dataset is included in the repository** under the `data/` directory.

### Real classification dataset
- **Train Set**: 195 healthy images (`data/Train/undiseased`) and 197 diseased images (`data/Train/diseased`).
- **Test Set**: 50 healthy images (`data/Test/undiseased`) and 50 diseased images (`data/Test/diseased`).

### Synthetic segmentation dataset
- A small synthetic segmentation dataset is included under `data/smoke_seg_data/` to validate the segmentation pipeline and produce demo assets.

---

## Results (Real Dataset Demo)

### Classification training results
The classification model was evaluated on the real test set (`data/Test`):

| Metric | Value |
|--------|-------|
| Test Accuracy | 0.9000 (90%) |
| Test Precision | 1.0000 (100%) |
| Test Recall | 0.8000 (80%) |
| Test F1-Score | 0.8889 (88.9%) |

### Segmentation (from prior smoke run on synthetic data)

| Metric | Value |
|--------|-------|
| Mean IoU | 0.8028 |
| Mean Dice | 0.8906 |
| Test samples | 6 |

---

## Artifacts

### Classification
- [`models/silkworm_model.h5`](models/silkworm_model.h5): Trained classifier model
- `outputs/training_history.png`: Accuracy and loss curves
- `reports/classification/metrics.json`: Accuracy, precision, recall, F1 metrics
- `reports/classification/confusion_matrix.png`: Confusion matrix plot

### Segmentation
- `model_seg.h5`: Trained segmentation model (after running train)
- `outputs/training_history_seg.json`: Training metrics per epoch
- `outputs/metrics_seg.json`: Mean IoU and Dice on test set
- `outputs/smoke_outputs/`: Predicted masks and overlay images

---

## How to Reproduce

### 1. Install dependencies
```bash
py -3.11 -m venv .venv311
.venv311\Scripts\activate
pip install -r requirements.txt
```

### 2. Train and evaluate classifier
```bash
.venv311\Scripts\python src\classification\train.py --use_class_weights --epochs 8 --batch 16
.venv311\Scripts\python src\classification\evaluate.py
```

### 3. Train and evaluate segmentation
```bash
.venv311\Scripts\python src\segmentation\train_segmentation.py --epochs 3 --batch 2 --quick
.venv311\Scripts\python src\segmentation\evaluate_segmentation.py --model model_seg.h5
.venv311\Scripts\python src\segmentation\predict_segmentation.py --model model_seg.h5
```

### 4. Run tests
```bash
.venv311\Scripts\python -m pytest -q
```

---

## Project Structure

```
testing/
├── data/
│   ├── Train/
│   │   ├── diseased/
│   │   └── undiseased/
│   ├── Test/
│   │   ├── diseased/
│   │   └── undiseased/
│   └── smoke_seg_data/
│       ├── images/
│       └── masks/
├── src/
│   ├── classification/
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── predict.py
│   │   └── batch_predict.py
│   └── segmentation/
│       ├── train_segmentation.py
│       ├── predict_segmentation.py
│       └── evaluate_segmentation.py
├── models/
│   ├── silkworm_model.h5
│   └── smoke_model.h5
├── outputs/
├── reports/
├── docs/
│   └── annotation.md
└── tests/
    └── test_segmentation_smoke.py
```
