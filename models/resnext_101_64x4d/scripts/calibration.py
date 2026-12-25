"""ResNeXt-101 64x4d preprocessing and ImageNet sample selection for compile.py and accuracy.py."""

from __future__ import annotations

import io
import json
import random
from pathlib import Path, PurePosixPath

import numpy as np
from model_inputs.images import image_names, read_images
from PIL import Image

# The checkpoint's declared preprocessing (pretrained_cfg in its config.json): a bilinear resize of the shorter
# side to 256 (224 / crop_pct 0.875, rounded down), a centre crop to 224x224, then the ImageNet mean
# and std, with channel constants in HWC order.
SHORTEST_EDGE = 256
CROP = 224
RESCALE = np.float32(1 / 255)
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
# imagenet-2012/cal holds cal2012/<image> and imagenet-2012/val holds val2012/<image>, each with
# annotations/labels_<split>.json, whose category IDs are the ImageNet class indices.
IMAGE_SUFFIXES = (".jpeg",)
# Calibration and fidelity draw only from cal2012, so no scored val2012 image calibrates the model.
CALIBRATION_SPLIT = "cal2012"
CALIBRATION_SEED = 42
VALIDATION_SPLIT = "val2012"
CLASSES = 1000
MODEL_DIR = Path(__file__).resolve().parents[1]


def prepare_calibration_data(dataset: Path, sample_count: int) -> np.ndarray:
    """Return the seeded cal2012 images as one NHWC float32 batch (the compiler takes channels-last)."""
    names = calibration_names(dataset, sample_count)
    images = read_images(dataset, names)

    return np.stack([preprocess_image(images[name]) for name in names])


def calibration_names(dataset: Path, count: int) -> list[str]:
    names = split_names(dataset, CALIBRATION_SPLIT)
    if count > len(names):
        raise ValueError(f"calibration requires {count} images, but {dataset} has {len(names)}")

    return random.Random(CALIBRATION_SEED).sample(names, count)


def split_names(dataset: Path, split: str) -> list[str]:
    names = [name for name in image_names(dataset, IMAGE_SUFFIXES) if PurePosixPath(name).parent.name == split]
    if not names:
        raise ValueError(f"{dataset} has no images under {split}/")
    return names


def preprocess_image(content: bytes) -> np.ndarray:
    """Decode, resize, centre-crop, and normalize one image to float32 HWC, matching torchvision's rounding."""
    with Image.open(io.BytesIO(content)) as source:
        image = source.convert("RGB")
    width, height = image.size
    if width <= height:
        size = (SHORTEST_EDGE, int(SHORTEST_EDGE * height / width))
    else:
        size = (int(SHORTEST_EDGE * width / height), SHORTEST_EDGE)
    image = image.resize(size, Image.Resampling.BILINEAR)
    left, top = int(round((image.width - CROP) / 2.0)), int(round((image.height - CROP) / 2.0))
    image = image.crop((left, top, left + CROP, top + CROP))
    return (np.asarray(image, dtype=np.float32) * RESCALE - MEAN) / STD


def validation_labels(dataset: Path) -> dict[str, int]:
    labels = json.loads((dataset / "annotations" / f"labels_{VALIDATION_SPLIT}.json").read_text(encoding="utf-8"))
    if len(labels["categories"]) != CLASSES:
        raise ValueError(f"expected {CLASSES} validation classes, found {len(labels['categories'])}")
    names = {image["id"]: f"{VALIDATION_SPLIT}/{image['file_name']}" for image in labels["images"]}
    return {names[annotation["image_id"]]: annotation["category_id"] for annotation in labels["annotations"]}


def fidelity_samples(dataset: Path) -> list[np.ndarray]:
    # Deferred so DevKit callers (accuracy.py) can import this module without model_registry.
    from model_registry.model import load_model

    selection = load_model(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)
    return [preprocess_image(images[name]) for name in names]


def fidelity_names(dataset: Path, seed: int, offset: int, samples: int) -> list[str]:
    names = split_names(dataset, CALIBRATION_SPLIT)
    if offset + samples > len(names):
        raise ValueError(f"fidelity selection needs {offset + samples} images, but {dataset} has {len(names)}")
    random.Random(seed).shuffle(names)
    return names[offset : offset + samples]
