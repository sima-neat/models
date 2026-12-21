"""DINO ResNet-50 image preprocessing and ImageNet fidelity sample selection for compile.py and accuracy.py."""

from __future__ import annotations

import io
import random
from pathlib import Path, PurePosixPath

import numpy as np
from model_inputs.images import image_names, read_images
from PIL import Image

# An antialiased bilinear resize straight to the 224x224 input, pixels scaled to 0..1, then ImageNet's mean and std,
# here in HWC order: the normalization facebookresearch/dino trains and evaluates with. DINO's eval_knn.py resizes to
# 256 and center-crops 224. A re-ID crop is stretched to the input instead, so this package stretches. PIL's bilinear
# resize filters over each output pixel's whole footprint when it shrinks. On 20 imagenet-2012 cal images it differs
# from torchvision's antialiased v2.Resize by at most one gray level.
SIZE = 224
RESCALE = np.float32(1 / 255)
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
# imagenet-2012/cal holds cal2012/<image>.
IMAGE_SUFFIXES = (".jpeg",)
CALIBRATION_SPLIT = "cal2012"
MODEL_DIR = Path(__file__).resolve().parents[1]


def preprocess_image(content: bytes) -> np.ndarray:
    """Decode, resize and normalize one image into a float32 HWC tensor."""
    with Image.open(io.BytesIO(content)) as source:
        image = source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return (np.asarray(image, dtype=np.float32) * RESCALE - MEAN) / STD


def select_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
    names = image_names(dataset, IMAGE_SUFFIXES)
    names = [name for name in names if PurePosixPath(name).parent.name == CALIBRATION_SPLIT]
    if offset + samples > len(names):
        raise ValueError(
            f"the selection needs {offset + samples} images, but {dataset} has {len(names)} under {CALIBRATION_SPLIT}/"
        )
    random.Random(seed).shuffle(names)
    return names[offset : offset + samples]


def load_images(dataset: Path, names: list[str]) -> np.ndarray:
    """Return the named images preprocessed and stacked in NHWC float32 order."""
    images = read_images(dataset, names)
    return np.stack([preprocess_image(images[name]) for name in names])


def fidelity_samples(dataset: Path) -> np.ndarray:
    from model_registry.model import load_model

    selection = load_model(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = select_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    return load_images(dataset, names)
