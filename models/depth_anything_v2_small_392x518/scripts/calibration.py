"""Depth Anything V2 preprocessing and NYU Depth V2 sample selection, shared by compile.py and accuracy.py."""

from __future__ import annotations

import random
from pathlib import Path, PurePosixPath

import numpy as np
from model_inputs.images import image_names, read_images

# The authors' inference transform for a 640x480 frame with 392 instead of 518 on the short side: keep the aspect
# ratio, round both sides to multiples of 14 (392x518), resize bicubically, and normalize with ImageNet statistics.
HEIGHT, WIDTH = 392, 518
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
# nyu-depth-v2 cal holds cal/rgb_NNNNN.jpg; val holds test/rgb_NNNNN.jpg, NYU's official test split.
CALIBRATION_SPLIT = "cal"
VALIDATION_SPLIT = "test"
IMAGE_PREFIX = "rgb_"
IMAGE_SUFFIXES = (".jpg",)


def preprocess_image(content: bytes) -> np.ndarray:
    """Decode, resize and normalize one image into a float32 HWC tensor of the model's input size."""
    import cv2

    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("could not decode image")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / np.float32(255)
    return (cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC) - MEAN) / STD


def split_names(dataset: Path, split: str) -> list[str]:
    names = [
        name
        for name in image_names(dataset, IMAGE_SUFFIXES)
        if PurePosixPath(name).name.startswith(IMAGE_PREFIX) and PurePosixPath(name).parent.name == split
    ]
    if not names:
        raise ValueError(f"{dataset} has no images under {split}/")
    return names


def calibration_samples(dataset: Path, count: int) -> np.ndarray:
    """The first count calibration images, in the archive's sorted order, preprocessed and stacked NHWC."""
    names = split_names(dataset, CALIBRATION_SPLIT)
    if count < 1 or count > len(names):
        raise ValueError(f"cannot take {count} calibration images from {len(names)}")
    names = names[:count]
    images = read_images(dataset, names)
    return np.stack([preprocess_image(images[name]) for name in names])


def fidelity_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
    """Validation images for the fidelity comparison, selected as declared in model.yaml."""
    names = split_names(dataset, VALIDATION_SPLIT)
    if offset + samples > len(names):
        raise ValueError(f"fidelity selection needs {offset + samples} images, but {dataset} has {len(names)}")
    random.Random(seed).shuffle(names)
    return names[offset : offset + samples]
