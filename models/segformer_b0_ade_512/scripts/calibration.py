"""SegFormer preprocessing and COCO image selection, shared by compile.py, its fidelity check and the FP32 baseline.

compile.py wraps the arrays prepare_calibration_data returns for the Model Compiler, and compares the quantized graph
with the ONNX on fidelity_samples.
"""

from __future__ import annotations

import io
import random
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from model_inputs.images import image_names, read_images
from PIL import Image

# The converted graph's one input is NCHW in ONNX, while AFE receives it NHWC.
INPUT = "pixel_values"
# SegformerImageProcessor: a bilinear stretch to 512x512, then ImageNet normalization, in HWC order.
IMAGE_SIZE = 512
RESCALE = np.float32(1 / 255)
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
# Calibration draws only from cal2017 and fidelity only from val2017, so no image does both.
CALIBRATION_SPLIT = "cal2017"
VALIDATION_SPLIT = "val2017"
CALIBRATION_SEED = 20261029


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return the seeded cal2017 images as one NHWC float32 batch, in sampling order.

    The ONNX input is NCHW. The Model Compiler takes calibration data channels-last.
    """
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)

    return np.stack([preprocess_image(images[name]) for name in names])


def calibration_names(dataset: Path, count: int) -> list[str]:
    """Return a seeded sample of the dataset's cal2017 images, in sampling order."""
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
    with Image.open(io.BytesIO(content)) as source:
        image = source.convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)

    return (np.asarray(image, dtype=np.float32) * RESCALE - MEAN) / STD


def fidelity_samples(dataset: Path, selection: Mapping[str, Any]) -> list[np.ndarray]:
    """The preprocessed val2017 images that model.yaml's numerical_fidelity selection declares, HWC float32."""
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)

    return [preprocess_image(images[name]) for name in names]


def fidelity_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
    """val2017 images for the fidelity comparison, selected as model.yaml declares."""
    names = split_names(dataset, VALIDATION_SPLIT)
    if offset + samples > len(names):
        raise ValueError(f"fidelity selection needs {offset + samples} images, but {dataset} has {len(names)}")

    random.Random(seed).shuffle(names)

    return names[offset : offset + samples]
