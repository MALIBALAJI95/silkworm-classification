import numpy as np
import tensorflow as tf

import sys
from pathlib import Path

# Allow importing the segmentation training script when running tests from repo root.
SEG_DIR = Path(__file__).resolve().parents[1] / "src" / "segmentation"
sys.path.insert(0, str(SEG_DIR))

from train_segmentation import unet  # noqa: E402


def test_unet_build_and_forward():
    model = unet((128, 128, 3))
    x = np.random.random((2, 128, 128, 3)).astype("float32")
    y = model.predict(x)
    assert y.shape == (2, 128, 128, 1)


if __name__ == "__main__":
    test_unet_build_and_forward()
    print("smoke test passed")
