"""Letterbox images for YOLO26 and select INT8 calibration images for compile.py.

accuracy.py and baseline_accuracy.py also import decode_image.
"""

from __future__ import annotations

import random
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from model_inputs.images import image_names, read_images

IMAGE_SIZE = 640
FILL = 114
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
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
    """Return one letterboxed RGB image scaled to [0, 1], HWC float32."""
    return letterbox(decode_image(content)).astype(np.float32) / np.float32(255)


def decode_image(content: bytes) -> np.ndarray:
    """Decode an encoded image to RGB, ignoring EXIF orientation as the COCO annotations do."""
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("could not decode image")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def letterbox(image: np.ndarray) -> np.ndarray:
    """Scale an RGB image to fit IMAGE_SIZE and pad it to a centered square, matching Ultralytics LetterBox."""
    height, width = image.shape[:2]
    gain = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    resized_width, resized_height = round(width * gain), round(height * gain)
    if (resized_width, resized_height) != (width, height):
        image = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    # The 0.1 offsets put an odd padding pixel on the right or bottom, as Ultralytics does.
    pad_x, pad_y = (IMAGE_SIZE - resized_width) / 2, (IMAGE_SIZE - resized_height) / 2
    left, right = round(pad_x - 0.1), round(pad_x + 0.1)
    top, bottom = round(pad_y - 0.1), round(pad_y + 0.1)

    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))
