"""Provide compile.py and baseline_accuracy.py with FCN-HRNet preprocessing and ADE20K image selection."""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np
from model_inputs.images import image_names, read_images

# The checkpoint's own pipeline, at the package's fixed input: OpenCV's bilinear resize (here a stretch to
# 512x512), then RGB order and MMSegmentation's mean and std in 0-255 units (the ImageNet statistics times 255), in HWC
# order.
IMAGE_SIZE = 512
MEAN = np.asarray([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.asarray([58.395, 57.12, 57.375], dtype=np.float32)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
# The ade20k cal archive holds 500 ADE20K training images, so no calibration image is a scored validation image.
CALIBRATION_SPLIT = "training"
CALIBRATION_SEED = 42


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return seeded training images as an NHWC float32 batch (the ONNX input is NCHW, AFE takes channels-last)."""
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)

    return np.stack([preprocess_image(images[name]) for name in names])


def calibration_names(dataset: Path, count: int) -> list[str]:
    names = split_names(dataset, CALIBRATION_SPLIT)
    if count < 1 or len(names) < count:
        raise ValueError(f"cannot select {count} calibration images from {len(names)} {CALIBRATION_SPLIT} images")

    return random.Random(CALIBRATION_SEED).sample(names, count)


def split_names(dataset: Path, split: str) -> list[str]:
    names = [name for name in image_names(dataset, IMAGE_SUFFIXES) if PurePosixPath(name).parent.name == split]
    if not names:
        raise ValueError(f"{dataset} has no images under {split}/")

    return names


def preprocess_image(content: bytes) -> np.ndarray:
    """Decode, stretch and normalize one image into the model's float32 HWC input."""
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("could not decode the image")

    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)

    return (cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) - MEAN) / STD


def fidelity_samples(dataset: Path, selection: Mapping[str, Any]) -> list[np.ndarray]:
    """The preprocessed training images that model.yaml's numerical_fidelity selection declares, HWC float32."""
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)

    return [preprocess_image(images[name]) for name in names]


def fidelity_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
    """Training images for the fidelity comparison, selected as model.yaml declares."""
    names = split_names(dataset, CALIBRATION_SPLIT)
    if offset + samples > len(names):
        raise ValueError(f"fidelity selection needs {offset + samples} images, but {dataset} has {len(names)}")

    random.Random(seed).shuffle(names)

    return names[offset : offset + samples]
