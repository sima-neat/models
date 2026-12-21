"""Prepare images on the host as Neat's preprocessing does by default, for baseline_accuracy.py only.

The geometry is Neat 0.6.2's. OpenCV and Pillow stand in for its samplers, so single pixels can round differently.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from PIL import Image


def letterbox_geometry(width: int, height: int, size: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    """Return the gain, resized (width, height) and (left, top, right, bottom) padding of a centered letterbox.

    The longer side fills size. Neat rounds the shorter side up and puts an odd padding pixel on the right or bottom.
    """
    longest_side = max(width, height)
    # Integer division rounds up exactly: width * gain can land just above a whole number.
    resized_width = -(-width * size // longest_side)
    resized_height = -(-height * size // longest_side)

    pad_x = size - resized_width
    pad_y = size - resized_height
    left, top = pad_x // 2, pad_y // 2

    return size / longest_side, (resized_width, resized_height), (left, top, pad_x - left, pad_y - top)


def letterbox(image: np.ndarray, size: int, *, fill: int = 114) -> np.ndarray:
    """Scale an HWC uint8 image to fit a size x size square, up or down, and center it on fill."""
    height, width = image.shape[:2]
    _, resized, (left, top, right, bottom) = letterbox_geometry(width, height, size)
    image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)

    return cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(fill, fill, fill))


def center_crop(image: np.ndarray, shorter_side: int, size: int, *, interpolation: str = "bilinear") -> np.ndarray:
    """Scale an HWC uint8 RGB image to shorter_side and cut the size x size center, as HWC uint8.

    Neat rounds the longer side down and a half-pixel crop offset to the even pixel. interpolation names a Pillow
    resampling filter, which antialiases when it shrinks an image.
    """
    if size > shorter_side:
        raise ValueError(f"cannot cut a {size}-pixel crop from a {shorter_side}-pixel shorter side")

    height, width = image.shape[:2]
    shortest = min(width, height)
    resized = (width * shorter_side // shortest, height * shorter_side // shortest)
    left, top = (round((side - size) / 2) for side in resized)

    scaled = Image.fromarray(image).resize(resized, Image.Resampling[interpolation.upper()])

    return np.asarray(scaled.crop((left, top, left + size, top + size)))


def normalize(image: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """Scale uint8 pixels to [0, 1], subtract mean and divide by std per channel, as HWC float32."""
    pixels = image.astype(np.float32) / np.float32(255)

    return (pixels - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
