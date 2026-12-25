"""Provide compile.py with EfficientSAM3 RepViT-M's fidelity images and prompts, and tests with its preprocessing.

No profile calibrates: both components run in BF16.
"""

from __future__ import annotations

import random
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np
from model_inputs.images import image_names, read_images
from surgery import IMAGE_SIZE

FIDELITY_SPLIT = "cal2017"
# One COCO name per fidelity image, of one to three word pieces.
FIDELITY_PROMPTS = ("person", "traffic light", "fire hydrant", "chair")
IMAGE_SUFFIXES = (".jpg", ".jpeg")


def fidelity_samples(dataset: Path, selection: dict[str, Any]) -> list[tuple[np.ndarray, str]]:
    """Return an NHWC image model input and a prompt for each image model.yaml's fidelity selection names."""
    seed, offset, count = (int(selection[key]) for key in ("seed", "offset", "samples"))
    names = image_names(dataset, IMAGE_SUFFIXES)
    names = [name for name in names if FIDELITY_SPLIT in PurePosixPath(name).parent.parts]
    if len(names) < offset + count:
        raise ValueError(
            f"the selection needs {offset + count} {FIDELITY_SPLIT} images, but {dataset} has {len(names)}"
        )
    random.Random(seed).shuffle(names)

    names = names[offset : offset + count]
    images = read_images(dataset, names)

    return [
        (preprocess_image(images[name])[None], prompt) for name, prompt in zip(names, FIDELITY_PROMPTS, strict=True)
    ]


def preprocess_image(content: bytes) -> np.ndarray:
    """Return Efficientsam3RepvitM.prepare_image of one encoded image, read without its EXIF orientation."""
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("cannot decode image")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)

    return image.astype(np.float32) / np.float32(127.5) - np.float32(1)
