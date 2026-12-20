"""Resize and normalize images the way Patch-NetVLAD extracts features, and select the compile-time images.

Only compile.py imports this module: prepare_calibration_data for every build, and select_images and load_images for
the fidelity images. It loads without the Model Compiler, so host tests read its selection directly.
"""

from __future__ import annotations

import io
import random
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from model_inputs.images import image_names, read_images
from PIL import Image

# Patch-NetVLAD's input_transform: Resize((480, 640)), ToTensor, then ImageNet normalization (HWC order here).
IMAGE_HEIGHT, IMAGE_WIDTH = 480, 640
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
# pitts30k/cal holds 1,000 Pitts30k-train database JPEGs under pitts30k/images/, beside the split and README.
IMAGE_ROOT = "pitts30k/images/"


def prepare_calibration_data(
    dataset: Path, sample_count: int, input_name: str, selection: dict[str, Any]
) -> Iterable[dict]:
    """The calibration images, ahead of the fidelity selection, as Model Compiler calibration data for input_name.

    The batch is NHWC, while the ONNX input is NCHW: the compiler takes calibration data channels-last and its
    importer reads the graph with layout="NCHW".
    """
    from afe.apis.defines import InputName
    from afe.core.utils import convert_data_generator_to_iterable
    from sima_utils.data.data_generator import DataGenerator

    samples = load_images(dataset, calibration_names(dataset, selection, sample_count))
    return convert_data_generator_to_iterable(DataGenerator({InputName(input_name): samples}))


def calibration_names(dataset: Path, selection: dict[str, Any], sample_count: int) -> tuple[str, ...]:
    """The first images of the fidelity seed's shuffle, which the fidelity comparison must start after."""
    if int(selection["offset"]) < sample_count:
        raise ValueError("the fidelity selection must begin after the calibration images")
    return select_images(dataset, int(selection["seed"]), 0, sample_count)


def select_images(dataset: Path, seed: int, start: int, count: int) -> tuple[str, ...]:
    """Return images start to start + count of a seeded shuffle of the dataset's Pittsburgh images."""
    names = [name for name in image_names(dataset, (".jpg",)) if name.startswith(IMAGE_ROOT)]
    if start < 0 or count < 1:
        raise ValueError("an image selection needs a non-negative start and a positive count")
    if len(names) < start + count:
        raise ValueError(f"{dataset} has {len(names)} Pittsburgh images, but {start + count} are required")
    random.Random(seed).shuffle(names)
    return tuple(names[start : start + count])


def load_images(dataset: Path, names: Sequence[str]) -> np.ndarray:
    """Return the selected images, preprocessed, as one NHWC float32 batch."""
    if not names:
        raise ValueError("at least one image must be selected")
    images = read_images(dataset, names)
    return np.stack([preprocess_image(images[name]) for name in names])


def preprocess_image(content: bytes) -> np.ndarray:
    """Decode one image and return the model input: 480x640 RGB, ImageNet-normalized, HWC float32."""
    with Image.open(io.BytesIO(content)) as source:
        # torchvision's Resize on a PIL image is PIL's antialiased bilinear resize to (width, height).
        image = source.convert("RGB").resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.Resampling.BILINEAR)
    return (np.asarray(image, dtype=np.float32) / np.float32(255) - MEAN) / STD
