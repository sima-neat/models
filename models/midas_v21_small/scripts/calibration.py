"""MiDaS v2.1 Small calibration and fidelity preprocessing and NYU Depth V2 sample selection for compile.py.

compile.py wraps the array prepare_calibration_data returns for the Model Compiler, and compares the quantized graph
with the ONNX on fidelity_samples. Both keep MiDaS's own unclamped float transform. baseline_accuracy.py shares only
the input size and normalization constants, and clamps the resized pixels as Neat does.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from model_inputs.images import image_names, read_images

# MiDaS's transform for midas_v21_small_256 at the square input of the authors' fixed-size exports (ONNX, OpenVINO):
# scale RGB to [0, 1], resize to 256x256 bicubically without keeping the aspect ratio, and normalize with the
# ImageNet mean and std.
HEIGHT = WIDTH = 256
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
# nyu-depth-v2 cal holds cal/rgb_NNNNN.jpg.
CALIBRATION_SPLIT = "cal"
CALIBRATION_SEED = 42
IMAGE_SUFFIXES = (".jpg",)
IMAGE_PREFIX = "rgb_"


def preprocess_image(content: bytes) -> np.ndarray:
    """Decode, resize and normalize one image into a float32 HWC tensor of the model's input size."""
    import cv2

    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("could not decode image")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / np.float32(255)
    return (cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC) - MEAN) / STD


def split_names(dataset: Path, split: str) -> list[str]:
    """The split's images; an archive holds them under its top-level directory."""
    names = [
        name
        for name in image_names(dataset, IMAGE_SUFFIXES)
        if PurePosixPath(name).parent.name == split and PurePosixPath(name).name.startswith(IMAGE_PREFIX)
    ]
    if not names:
        raise ValueError(f"{dataset} has no images under {split}/")
    return names


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """A seeded sample of the calibration images, preprocessed and stacked in NHWC order.

    The ONNX input is NCHW. The Model Compiler takes calibration data channels-last.
    """
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)

    return np.stack([preprocess_image(images[name]) for name in names])


def calibration_names(dataset: Path, count: int) -> list[str]:
    """A seeded sample of count calibration images, in sampling order."""
    names = split_names(dataset, CALIBRATION_SPLIT)
    if count > len(names):
        raise ValueError(f"calibration requires {count} images, but {dataset} has {len(names)}")

    return random.Random(CALIBRATION_SEED).sample(names, count)


def fidelity_samples(dataset: Path, selection: Mapping[str, Any]) -> list[np.ndarray]:
    """The preprocessed calibration images that model.yaml's numerical_fidelity selection declares, HWC float32."""
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)

    return [preprocess_image(images[name]) for name in names]


def fidelity_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
    """Calibration images for the fidelity comparison, selected as declared in model.yaml."""
    names = split_names(dataset, CALIBRATION_SPLIT)
    if offset + samples > len(names):
        raise ValueError(f"fidelity selection needs {offset + samples} images, but {dataset} has {len(names)}")
    random.Random(seed).shuffle(names)
    return names[offset : offset + samples]
