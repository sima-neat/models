"""Provide compile.py with seeded calibration and fidelity images, and the accuracy scripts with their preprocessing."""

from __future__ import annotations

import random
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from model_inputs.images import image_names, read_images

MODEL_DIR = Path(__file__).resolve().parents[1]
# Same as surgery.IMAGE_SIZE. The DevKit imports this module and has no ONNX, which surgery.py needs.
IMAGE_SIZE = 640
# Upstream subtracts this from each BGR pixel in [0, 255] and does not divide.
BGR_MEAN = (104.0, 117.0, 123.0)
# Upstream trains on images padded with its mean. The DevKit letterbox pads with one gray, and this is the nearest.
FILL = 114
IMAGE_SUFFIXES = (".jpg", ".jpeg")
# The calibration archive holds WIDER FACE training images, so no scored validation image calibrates the model.
CALIBRATION_SPLIT = "WIDER_train"
# Any fixed seed makes every build calibrate on the same images. model.yaml's numerical_fidelity selection names the
# same seed with an offset past the calibration images, so no fidelity image calibrates the model.
CALIBRATION_SEED = 42


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return the seeded training images as one NHWC float32 batch (channels-last for the compiler)."""
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)

    return np.stack([preprocess_image(images[name]) for name in names])


def calibration_names(dataset: Path, count: int) -> list[str]:
    """Return the first count training images of the seeded order."""
    names = shuffled_names(dataset, CALIBRATION_SEED)
    if count < 1 or len(names) < count:
        raise ValueError(f"cannot select {count} calibration images from {len(names)} {CALIBRATION_SPLIT} images")

    return names[:count]


def fidelity_samples(dataset: Path) -> list[np.ndarray]:
    """Return the images model.yaml's numerical_fidelity selects, each preprocessed as the calibration images are."""
    # Deferred so the DevKit's accuracy.py can import this module without model_registry.
    from model_registry.model import load_model

    selection = load_model(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)

    return [preprocess_image(images[name]) for name in names]


def fidelity_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
    names = shuffled_names(dataset, seed)
    if offset + samples > len(names):
        raise ValueError(f"fidelity selection needs {offset + samples} images, but {dataset} has {len(names)}")

    return names[offset : offset + samples]


def shuffled_names(dataset: Path, seed: int) -> list[str]:
    """Return the image paths under the training folder, which sits below the archive's own top folder, in a
    seeded random order."""
    names = [
        name for name in image_names(dataset, IMAGE_SUFFIXES) if CALIBRATION_SPLIT in PurePosixPath(name).parent.parts
    ]
    random.Random(seed).shuffle(names)

    return names


def preprocess_image(content: bytes) -> np.ndarray:
    """Return one encoded image as letterboxed BGR values minus the upstream mean, HWC float32."""
    return letterbox(decode_image(content)).astype(np.float32) - np.array(BGR_MEAN, dtype=np.float32)


def decode_image(content: bytes) -> np.ndarray:
    """Decode an encoded image to BGR as stored, ignoring any EXIF orientation, as the performance input is read."""
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("could not decode image")

    return image


def letterbox(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    _, resized, (left, top, right, bottom) = letterbox_geometry(width, height)
    if resized != (width, height):
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)

    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))


def letterbox_geometry(width: int, height: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    """Return the centered letterbox gain, resized (width, height) and (left, top, right, bottom) padding."""
    gain = min(IMAGE_SIZE / height, IMAGE_SIZE / width)
    resized = (round(width * gain), round(height * gain))
    pad_x, pad_y = (IMAGE_SIZE - resized[0]) / 2, (IMAGE_SIZE - resized[1]) / 2

    # The 0.1 offsets put an odd padding pixel on the right or bottom, with a deterministic centered origin.
    return gain, resized, (round(pad_x - 0.1), round(pad_y - 0.1), round(pad_x + 0.1), round(pad_y + 0.1))
