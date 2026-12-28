"""Select SuperPoint's INT8 calibration images from the hpatches cal variant and prepare them as model inputs.

compile.py calls prepare_calibration_data for a build profile that declares calibration_samples and wraps the
returned array for the Model Compiler.
"""

from __future__ import annotations

import random
from pathlib import Path, PurePosixPath

import numpy as np
from keypoints import decode_image, preprocess
from model_inputs.images import image_names, read_images

IMAGE_SUFFIXES = (".ppm",)
# Calibration draws only from the cal sequences, so no scored hpatches-val sequence calibrates the model.
CALIBRATION_SPLIT = "cal"
CALIBRATION_SEED = 20261023


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return the seeded cal images as one NHWC float32 batch of grayscale model inputs, in sampling order.

    The ONNX input is NCHW. The Model Compiler takes calibration data channels-last.
    """
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)

    return np.stack([preprocess(decode_image(images[name])) for name in names])[..., None]


def calibration_names(dataset: Path, count: int) -> list[str]:
    """Return a seeded sample of the images of the cal sequences, hpatches/cal/<sequence>/<k>.ppm, in sampling order."""
    names = image_names(dataset, IMAGE_SUFFIXES)
    names = [name for name in names if PurePosixPath(name).parent.parent.name == CALIBRATION_SPLIT]
    if count < 1 or len(names) < count:
        raise ValueError(f"cannot select {count} calibration images from {len(names)} {CALIBRATION_SPLIT} images")

    return random.Random(CALIBRATION_SEED).sample(names, count)
