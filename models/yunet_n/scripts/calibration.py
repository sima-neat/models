"""Prepare YuNet's centered, zero-padded BGR pixel inputs, and select the INT8 calibration and fidelity images."""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from model_inputs.images import image_names, read_images
from surgery import IMAGE_SIZE

# YuNet takes raw BGR pixel values; OpenCV's FaceDetectorYN pads its input with zeros.
FILL = 0
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
# The wider-face cal archive holds training images only, so no scored validation image calibrates the model.
CALIBRATION_SPLIT = "WIDER_train"
CALIBRATION_SEED = 42


def letterbox_geometry(width: int, height: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    """Return the centered letterbox gain, resized (width, height) and (left, top, right, bottom) padding."""
    gain = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    resized = (round(width * gain), round(height * gain))
    pad_x, pad_y = (IMAGE_SIZE - resized[0]) / 2, (IMAGE_SIZE - resized[1]) / 2
    # The 0.1 offsets put an odd padding pixel on the right or bottom, with a deterministic centered origin.
    return gain, resized, (round(pad_x - 0.1), round(pad_y - 0.1), round(pad_x + 0.1), round(pad_y + 0.1))


def decode_image(content: bytes) -> np.ndarray:
    """Decode an encoded image to BGR, ignoring EXIF orientation as the WIDER FACE boxes do."""
    import cv2

    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("could not decode image")
    return image


def letterbox(image: np.ndarray) -> np.ndarray:
    """Scale a BGR image to fit IMAGE_SIZE, up or down, and zero-pad it to a centered square."""
    import cv2

    height, width = image.shape[:2]
    _, resized, (left, top, right, bottom) = letterbox_geometry(width, height)
    if resized != (width, height):
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))


def preprocess_image(content: bytes) -> np.ndarray:
    """Return the model input for one encoded image: letterboxed BGR values in [0, 255], HWC float32."""
    return letterbox(decode_image(content)).astype(np.float32)


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return the selected calibration images as one NHWC float32 batch (channels-last for the compiler)."""
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)

    return np.stack([preprocess_image(images[name]) for name in names])


def calibration_names(dataset: Path, count: int) -> list[str]:
    """The first count images of the seeded order; the fidelity check reads images after them."""
    names = shuffled_training_images(dataset, CALIBRATION_SEED)
    if count < 1 or len(names) < count:
        raise ValueError(f"cannot select {count} calibration images from {len(names)} {CALIBRATION_SPLIT} images")
    return names[:count]


def fidelity_samples(dataset: Path, selection: Mapping[str, Any]) -> list[np.ndarray]:
    """The training images model.yaml's numerical_fidelity selection declares, preprocessed to HWC float32."""
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)

    return [preprocess_image(images[name]) for name in names]


def fidelity_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
    """Training images for the fidelity comparison, selected as model.yaml declares."""
    names = shuffled_training_images(dataset, seed)
    if offset + samples > len(names):
        raise ValueError(f"fidelity selection needs {offset + samples} images, but {dataset} has {len(names)}")
    return names[offset : offset + samples]


def shuffled_training_images(dataset: Path, seed: int) -> list[str]:
    """The archive's training images in a seeded random order."""
    names = [name for name in image_names(dataset, IMAGE_SUFFIXES) if CALIBRATION_SPLIT in PurePosixPath(name).parts]
    if not names:
        raise ValueError(f"{dataset} has no {CALIBRATION_SPLIT} images")
    random.Random(seed).shuffle(names)
    return names
