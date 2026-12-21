"""Stretch and normalize images for DETR and select INT8 calibration images for compile.py.

baseline_accuracy.py also imports MEAN and STD.
"""

from __future__ import annotations

import io
import random
from pathlib import Path, PurePosixPath

import numpy as np
from model_inputs.images import image_names, read_images
from PIL import Image
from surgery import INPUT_HEIGHT, INPUT_WIDTH

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
# Calibration draws only from cal2017, so no scored val2017 image calibrates the model.
CALIBRATION_SPLIT = "cal2017"
CALIBRATION_SEED = 20260930


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return seeded cal2017 images as an NHWC float32 batch (the ONNX input is NCHW, AFE takes channels-last)."""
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
    """Return one stretched, ImageNet-normalized RGB image, HWC float32."""
    with Image.open(io.BytesIO(content)) as image:
        array = np.asarray(stretch(image.convert("RGB")), dtype=np.float32) / np.float32(255)

    return (array - MEAN) / STD


def stretch(image: Image.Image) -> Image.Image:
    # DETR trained with padding masked out and the export reads every pixel, so stretching avoids padding artifacts.
    return image.resize((INPUT_WIDTH, INPUT_HEIGHT), Image.Resampling.BILINEAR)
