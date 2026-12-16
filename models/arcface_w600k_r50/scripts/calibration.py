"""ArcFace preprocessing and face-crop selection, shared by compile.py and accuracy.py.

The model takes a face already aligned to InsightFace's five-point template, as python-package/insightface/utils/
face_align.py does at the pinned revision: a similarity transform to a 112x112 crop. The dataset variants hold the
crops aligned, and an application aligns its own frames the same way before it calls the model.
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
from model_inputs.images import image_names, read_images
from PIL import Image

# InsightFace's ArcFace preprocessing, with channel constants in HWC order: pixels / 127.5 - 1.
CROP = 112
RESCALE = np.float32(1 / 255)
MEAN = np.asarray([0.5, 0.5, 0.5], dtype=np.float32)
STD = np.asarray([0.5, 0.5, 0.5], dtype=np.float32)
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
CALIBRATION_SEED = 42


def preprocess_image(content: bytes) -> np.ndarray:
    """Decode and normalize one aligned face crop into a float32 HWC tensor; a crop of another size is an error."""
    with Image.open(io.BytesIO(content)) as source:
        image = source.convert("RGB")
    if image.size != (CROP, CROP):
        raise ValueError(f"expected a {CROP}x{CROP} aligned face crop, found {image.width}x{image.height}")
    return (np.asarray(image, dtype=np.float32) * RESCALE - MEAN) / STD


def calibration_samples(dataset: Path, count: int) -> np.ndarray:
    """A seeded sample of the dataset's aligned crops, preprocessed and stacked in NHWC order."""
    names = image_names(dataset, IMAGE_SUFFIXES)
    if count > len(names):
        raise ValueError(f"calibration requires {count} face crops, but {dataset} has {len(names)}")
    selected = random.Random(CALIBRATION_SEED).sample(names, count)
    images = read_images(dataset, selected)
    return np.stack([preprocess_image(images[name]) for name in selected])
