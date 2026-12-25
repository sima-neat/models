"""Provide compile.py with seeded stretched RGB calibration batches and accuracy scripts with decode_image."""

from __future__ import annotations

import random
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from model_inputs.images import image_names, read_images

IMAGE_SIZE = 300
MEAN = np.full(3, 0.5, np.float32)
STD = np.full(3, 0.5, np.float32)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
# Calibration draws only from cal2017, so no scored val2017 image calibrates the model.
CALIBRATION_SPLIT = "cal2017"
CALIBRATION_SEED = 20261028


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return the seeded cal2017 images as one NHWC float32 batch (channels-last for the compiler)."""
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)

    return np.stack([preprocess_image(images[name]) for name in names])


def calibration_names(dataset: Path, count: int) -> list[str]:
    names = image_names(dataset, IMAGE_SUFFIXES)
    names = [name for name in names if PurePosixPath(name).parent.name == CALIBRATION_SPLIT]
    if count < 1 or len(names) < count:
        raise ValueError(f"cannot select {count} calibration images from {len(names)} {CALIBRATION_SPLIT} images")

    return random.Random(CALIBRATION_SEED).sample(names, count)


def preprocess_image(content: bytes) -> np.ndarray:
    """Return one encoded image stretched to the input size and scaled to [-1, 1], HWC float32 RGB, as Neat does."""
    image = cv2.resize(decode_image(content), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)

    return (image.astype(np.float32) / np.float32(255) - MEAN) / STD


def decode_image(content: bytes) -> np.ndarray:
    """Decode an encoded image to RGB, ignoring EXIF orientation as the COCO annotations do."""
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("could not decode image")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
