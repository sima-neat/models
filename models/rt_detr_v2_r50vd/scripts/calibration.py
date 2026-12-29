"""Provide compile.py with RT-DETRv2 R50vd fidelity image selection, preprocessing and Top300 proposal selection."""

from __future__ import annotations

import io
import random
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import numpy as np
from model_inputs.images import image_names, read_images
from PIL import Image

IMAGE_SIZE = 640
QUERY_COUNT = 300
# Proposals the backbone scores, one per cell of its 80x80, 40x40 and 20x20 maps, and the decoder width.
TOKENS = 8400
WIDTH = 256
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".webp")
# A COCO root can hold val2017/ beside cal2017/. Fidelity then draws only from cal2017/ and its subfolders, so no
# scored val2017 image measures the model. A dataset without cal2017/ supplies all of its images.
CALIBRATION_SPLIT = "cal2017"
# RT-DETRv2 takes RGB scaled to [0, 1] with no ImageNet mean or std.
MEAN = np.zeros(3, np.float32)
STD = np.ones(3, np.float32)


def load_images(dataset: Path, names: Sequence[str]) -> np.ndarray:
    if not names:
        raise ValueError("at least one image must be selected")
    images = read_images(dataset, names)
    return np.stack([preprocess_image(images[name]) for name in names])


def preprocess_image(content: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(content)) as image:
        resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (array - MEAN[:, None, None]) / STD[:, None, None]


def channels_last(images: np.ndarray) -> np.ndarray:
    """Return an NCHW batch as the contiguous NHWC batch the compiled backbone takes."""
    return np.ascontiguousarray(images.transpose(0, 2, 3, 1))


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
    """The images fidelity draws from: cal2017's if the dataset has any, else all of its images."""
    names = image_names(dataset, IMAGE_SUFFIXES)
    split = [name for name in names if CALIBRATION_SPLIT in PurePosixPath(name).parent.parts]
    return split or names


def decoder_inputs(outputs):
    memory, content, scores, references = outputs
    return memory, *select_top_queries(scores, content, references)


def select_top_queries(scores, content, reference_logits):
    """Gather content and raw references in stable Top300 order, never attention memory."""
    shapes = (scores.shape, content.shape, reference_logits.shape)
    if shapes != ((1, TOKENS), (1, TOKENS, WIDTH), (1, TOKENS, 4)):
        raise ValueError(f"proposal shapes {shapes}, expected (1, {TOKENS}), (1, {TOKENS}, {WIDTH}), (1, {TOKENS}, 4)")
    tensors = (scores, content, reference_logits)
    if any(x.dtype != np.float32 or not np.isfinite(x).all() for x in tensors):
        dtypes = [str(x.dtype) for x in tensors]
        raise ValueError(f"proposal dtypes {dtypes} or non-finite values, expected finite float32")
    order = np.argsort(-scores, axis=1, kind="stable")[0, :QUERY_COUNT]
    return tuple(x[0, order, :].reshape(1, QUERY_COUNT, x.shape[-1]) for x in (content, reference_logits))
