"""Provide accuracy.py with dataset/pair parsing, pixel unmapping and worker scoring.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from calibration import IMAGE_HEIGHT, IMAGE_WIDTH, Pair, pairs_file

# A pairs line: both image names, both rotations, both 3x3 intrinsics and the 4x4 pose from image 0 to image 1.
PAIR_FIELDS = 38


@dataclass(frozen=True)
class Image:
    """An image's original size and the quarter turns its SuperPoint input was rotated by."""

    width: int
    height: int
    rotation: int


@dataclass(frozen=True)
class GroundTruth:
    """A pair's ground truth: each image's intrinsics, at its original size, and the pose from image 0 to image 1."""

    intrinsics0: np.ndarray
    intrinsics1: np.ndarray
    pose: np.ndarray


def read_images(root: Path) -> dict[str, Image]:
    images = {}
    for line in (root / "annotations" / "images.txt").read_text(encoding="utf-8").splitlines():
        name, width, height, rotation, _ = line.split()
        images[name] = Image(int(width), int(height), int(rotation) % 4)
    return images


def read_ground_truth(root: Path) -> dict[Pair, GroundTruth]:
    truths = {}
    for line in pairs_file(root).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != PAIR_FIELDS:
            raise ValueError(f"a pairs line has {len(fields)} fields, expected {PAIR_FIELDS}: {line[:80]}")
        # images.txt holds each image's rotation, while the ground truth is for the unrotated images.
        values = np.asarray(fields[4:], np.float64)
        truths[Pair(fields[0], fields[1])] = GroundTruth(
            values[:9].reshape(3, 3), values[9:18].reshape(3, 3), values[18:].reshape(4, 4)
        )
    return truths


def original_pixels(keypoints: np.ndarray, image: Image) -> np.ndarray:
    """Keypoints in pixels of SuperPoint's 640x480 input, in pixels of the original image. The input is the image
    stretched to 640x480, or for an odd number of quarter turns to 480x640, then turned as numpy's rot90 turns it; the
    turns are undone before the stretch."""
    x, y = keypoints[:, 0], keypoints[:, 1]
    width, height = (IMAGE_HEIGHT, IMAGE_WIDTH) if image.rotation % 2 else (IMAGE_WIDTH, IMAGE_HEIGHT)
    if image.rotation == 1:
        x, y = width - 1 - y, x
    elif image.rotation == 2:
        x, y = width - 1 - x, height - 1 - y
    elif image.rotation == 3:
        x, y = y, height - 1 - x
    return np.stack([x * image.width / width, y * image.height / height], 1)


def scored(score: Callable, items: Iterable[tuple], workers: int) -> Iterator:
    """Yield score(*item) in item order. Worker threads score earlier items while the caller produces the next one."""
    with ThreadPoolExecutor(workers) as scorers:
        pending = deque()
        for item in items:
            pending.append(scorers.submit(score, *item))

            # Bound the number of items held in memory when the scorers fall behind.
            if len(pending) > 2 * workers:
                yield pending.popleft().result()

        while pending:
            yield pending.popleft().result()
