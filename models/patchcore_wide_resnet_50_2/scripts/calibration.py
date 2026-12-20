"""PatchCore Wide ResNet-50-2 preprocessing and the seeded selection of imagenet-2012 cal images, used by compile.py
and accuracy.py."""

from __future__ import annotations

import random
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from model_inputs.images import image_names, read_images

# The patchcore-anomaly-detector example in sima-neat/apps: OpenCV's bilinear resize straight to 224x224, without a
# crop, so a defect at the edge of the frame stays in view, then ImageNet's mean and std, here in HWC order.
SIZE = 224
RESCALE = np.float32(1 / 255)
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
# imagenet-2012/cal holds cal2012/<image>.
IMAGE_SUFFIXES = (".jpeg",)
CALIBRATION_SPLIT = "cal2012"


def preprocess_image(content: bytes) -> np.ndarray:
    """Decode, resize and normalize one image into a float32 RGB HWC tensor."""
    bgr = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cannot decode the image")
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) * RESCALE - MEAN) / STD


def shuffled_names(dataset: Path, seed: int) -> list[str]:
    """The imagenet-2012 cal images in the order random.Random(seed) shuffles their sorted names into. Calibration
    takes the first images of this order and numerical fidelity a later span, so the two never share an image."""
    names = image_names(dataset, IMAGE_SUFFIXES)
    names = [name for name in names if PurePosixPath(name).parent.name == CALIBRATION_SPLIT]
    if not names:
        raise ValueError(f"{dataset} has no images under {CALIBRATION_SPLIT}/")
    random.Random(seed).shuffle(names)
    return names


def select_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
    """samples images from offset in the seeded order."""
    names = shuffled_names(dataset, seed)
    if offset + samples > len(names):
        raise ValueError(
            f"the selection needs {offset + samples} images, but {dataset} has {len(names)} under {CALIBRATION_SPLIT}/"
        )
    return names[offset : offset + samples]


def load_images(dataset: Path, names: list[str]) -> np.ndarray:
    """The named images, preprocessed and stacked in NHWC order."""
    images = read_images(dataset, names)
    return np.stack([preprocess_image(images[name]) for name in names])
