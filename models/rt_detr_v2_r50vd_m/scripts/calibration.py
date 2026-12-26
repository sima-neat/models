"""Provide convert.py and compile.py with RT-DETRv2 R50vd-m's sample images and the CPU steps around its decoder."""

from __future__ import annotations

import io
import random
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np
from model_inputs.images import image_names, read_images
from surgery import IMAGE_SIZE, MAP_SIDES, QUERY_COUNT, REFERENCE_BOUND, WIDTH

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
# A COCO root can hold val2017/ beside cal2017/. Calibration and fidelity then draw only from cal2017/ and its
# subfolders, so no scored val2017 image shapes or measures the model. A dataset without cal2017/ supplies all of its
# images.
CALIBRATION_SPLIT = "cal2017"
# RT-DETRv2 takes RGB scaled to [0, 1] with no ImageNet mean or std.
MEAN = np.zeros(3, np.float32)
STD = np.ones(3, np.float32)
# The anchor of a stride-8 cell covers this share of the image, twice as much per coarser map.
ANCHOR_SIZE = 0.05
ANCHOR_MARGIN = 0.01


def load_images(dataset: Path, names: Sequence[str]) -> np.ndarray:
    if not names:
        raise ValueError("at least one image must be selected")
    images = read_images(dataset, names)
    return np.stack([preprocess_image(images[name]) for name in names])


def preprocess_image(content: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(content)) as image:
        resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (array - MEAN[:, None, None]) / STD[:, None, None]


def select_images(dataset: Path, seed: int, start: int, count: int) -> tuple[str, ...]:
    """Return images start to start + count of the seeded shuffle of calibration_split_names."""
    names = calibration_split_names(dataset)
    if start < 0 or count < 1:
        raise ValueError(f"image selection start {start} and count {count}, expected start >= 0 and count >= 1")
    if len(names) < start + count:
        raise ValueError(f"dataset contains {len(names)} images, but {start + count} are required")
    random.Random(seed).shuffle(names)
    return tuple(names[start : start + count])


def calibration_split_names(dataset: Path) -> list[str]:
    """The images calibration and fidelity draw from: cal2017's if the dataset has any, else all of its images."""
    names = image_names(dataset, IMAGE_SUFFIXES)
    split = [name for name in names if CALIBRATION_SPLIT in PurePosixPath(name).parent.parts]
    return split or names


def select_queries(outputs: Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
    """The decoder's inputs from the backbone's NCHW feature maps, scores and offsets, as inference.py selects them."""
    *maps, scores, offsets = outputs
    logits, inside = anchors()
    order = proposal_order(scores)

    features = np.concatenate([feature_map.reshape(WIDTH, -1).T for feature_map in maps])
    selected = features[order] * inside[order, None]
    references = np.clip(offsets[0, order] + logits[order], -REFERENCE_BOUND, REFERENCE_BOUND)

    return *maps, selected[None].astype(np.float32), references[None].astype(np.float32)


def proposal_order(scores: np.ndarray) -> np.ndarray:
    return np.argsort(-scores[0], kind="stable")[:QUERY_COUNT]


def decode_boxes(outputs: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Normalized cxcywh boxes and class logits from the decoder's outputs."""
    references, offsets, logits = outputs
    return 1 / (1 + np.exp(-(references + offsets))), logits


@lru_cache(maxsize=1)
def anchors() -> tuple[np.ndarray, np.ndarray]:
    """Each map cell's anchor box as cxcywh logits, and whether the anchor lies inside the image margin.

    An anchor outside the margin is infinite, so its offset changes nothing and its reference is the bound.
    """
    boxes = []
    for level, side in enumerate(MAP_SIDES):
        centers = (np.arange(side, dtype=np.float32) + 0.5) / side
        y, x = np.meshgrid(centers, centers, indexing="ij")
        size = np.full_like(x, ANCHOR_SIZE * 2.0**level)
        boxes.append(np.stack([x, y, size, size], axis=-1).reshape(-1, 4))
    anchor = np.concatenate(boxes)

    inside = ((anchor > ANCHOR_MARGIN) & (anchor < 1 - ANCHOR_MARGIN)).all(axis=1)
    logits = np.where(inside[:, None], np.log(anchor / (1 - anchor)), np.inf).astype(np.float32)

    return logits, inside
