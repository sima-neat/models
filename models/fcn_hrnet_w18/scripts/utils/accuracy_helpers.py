"""Provide accuracy.py with ADE20K image-size scanning.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

# Copied from models/segformer_b0_ade_512/scripts/utils/accuracy_helpers.py

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PIL import Image


def max_image_size(images: Sequence[Path], minimum: tuple[int, int]) -> tuple[int, int]:
    """Return the width and height needed for all images, starting at the model's input capacity."""
    max_width, max_height = minimum
    for image in images:
        with Image.open(image) as source:
            width, height = source.size
        max_width, max_height = max(max_width, width), max(max_height, height)

    return max_width, max_height
