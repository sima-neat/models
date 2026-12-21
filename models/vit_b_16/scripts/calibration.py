"""ViT-B/16 preprocessing and ImageNet sample selection for compile.py and accuracy.py."""

from __future__ import annotations

import io
import json
import random
from pathlib import Path, PurePosixPath

import numpy as np
from model_inputs.images import image_names, read_images
from PIL import Image

# The checkpoint's declared preprocessing (its preprocessor_config.json): a bilinear resize straight to 224x224,
# then mean and std 0.5, with channel constants in HWC order.
SIZE = 224
RESCALE = np.float32(1 / 255)
MEAN = np.asarray([0.5, 0.5, 0.5], dtype=np.float32)
STD = np.asarray([0.5, 0.5, 0.5], dtype=np.float32)
# imagenet-2012/cal holds cal2012/<image> and imagenet-2012/val holds val2012/<image>, each with
# annotations/labels_<split>.json, whose category IDs are the ImageNet class indices.
IMAGE_SUFFIXES = (".jpeg",)
CALIBRATION_SPLIT = "cal2012"
VALIDATION_SPLIT = "val2012"
CLASSES = 1000
MODEL_DIR = Path(__file__).resolve().parents[1]


def preprocess_image(content: bytes) -> np.ndarray:
    """Decode, resize, and normalize one image to float32 HWC."""
    with Image.open(io.BytesIO(content)) as source:
        image = source.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return (np.asarray(image, dtype=np.float32) * RESCALE - MEAN) / STD


def split_names(dataset: Path, split: str) -> list[str]:
    names = [name for name in image_names(dataset, IMAGE_SUFFIXES) if PurePosixPath(name).parent.name == split]
    if not names:
        raise ValueError(f"{dataset} has no images under {split}/")
    return names


def validation_labels(dataset: Path) -> dict[str, int]:
    labels = json.loads((dataset / "annotations" / f"labels_{VALIDATION_SPLIT}.json").read_text(encoding="utf-8"))
    if len(labels["categories"]) != CLASSES:
        raise ValueError(f"expected {CLASSES} validation classes, found {len(labels['categories'])}")
    names = {image["id"]: f"{VALIDATION_SPLIT}/{image['file_name']}" for image in labels["images"]}
    return {names[annotation["image_id"]]: annotation["category_id"] for annotation in labels["annotations"]}


def fidelity_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
    names = split_names(dataset, CALIBRATION_SPLIT)
    if offset + samples > len(names):
        raise ValueError(f"fidelity selection needs {offset + samples} images, but {dataset} has {len(names)}")
    random.Random(seed).shuffle(names)
    return names[offset : offset + samples]


def fidelity_samples(dataset: Path) -> list[np.ndarray]:
    # Deferred so DevKit callers (accuracy.py) can import this module without model_registry.
    from model_registry.model import load_model

    selection = load_model(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)
    return [preprocess_image(images[name]) for name in names]
