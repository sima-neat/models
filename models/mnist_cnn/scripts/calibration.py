"""Read MNIST digits and prepare them for compile.py, accuracy.py and baseline_accuracy.py."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from model_inputs.images import read_images

# The dataset holds four IDX files. An image file has a 16-byte header and a label file an 8-byte one.
SPLITS = {
    "train": ("train-images-idx3-ubyte", "train-labels-idx1-ubyte"),
    "test": ("t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"),
}
IMAGE_SIZE = 28
CALIBRATION_SEED = 0


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return a seeded draw of training digits as one NHWC float32 batch (the compiler takes channels-last)."""
    digits, _ = read_split(dataset, "train")
    if sample_count > len(digits):
        raise ValueError(f"calibration requires {sample_count} digits, but {dataset} has {len(digits)}")

    selected = random.Random(CALIBRATION_SEED).sample(range(len(digits)), sample_count)

    return preprocess(digits[selected])[..., np.newaxis]


def read_split(dataset: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return a split's uint8 [N, 28, 28] digits, white on black, and their uint8 [N] labels."""
    files = read_images(dataset, SPLITS[split])
    images, labels = (files[name] for name in SPLITS[split])

    digits = np.frombuffer(images, np.uint8, offset=16).reshape(-1, IMAGE_SIZE, IMAGE_SIZE)
    classes = np.frombuffer(labels, np.uint8, offset=8)
    if len(digits) != len(classes):
        raise ValueError(f"the {split} split has {len(digits)} digits and {len(classes)} labels")

    return digits, classes


def preprocess(digits: np.ndarray) -> np.ndarray:
    """Scale uint8 pixels to float32 [0, 1], as Neat does on the DevKit."""
    return digits.astype(np.float32) / 255
