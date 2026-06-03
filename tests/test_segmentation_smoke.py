import numpy as np
import tensorflow as tf

from train_segmentation import unet


def test_unet_build_and_forward():
    model = unet((128, 128, 3))
    x = np.random.random((2, 128, 128, 3)).astype("float32")
    y = model.predict(x)
    assert y.shape == (2, 128, 128, 1)


if __name__ == "__main__":
    test_unet_build_and_forward()
    print("smoke test passed")
