"""Provide accuracy.py with HPatches sequence loading.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from keypoints import HEIGHT, WIDTH, decode_image


def load_sequence(
    directory: Path, targets: Sequence[int] = range(2, 7)
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Original RGB frames and their homographies from image 1, scaled to the model grid."""

    def image_and_scale(index: int) -> tuple[np.ndarray, np.ndarray]:
        image = decode_image((directory / f"{index}.ppm").read_bytes())
        height, width = image.shape[:2]

        return image, np.diag([WIDTH / width, HEIGHT / height, 1.0])

    reference, reference_scale = image_and_scale(1)
    pairs = []

    for index in targets:
        target, scale = image_and_scale(index)
        matrix = np.loadtxt(directory / f"H_1_{index}")
        pairs.append((target, scale @ matrix @ np.linalg.inv(reference_scale)))

    return reference, pairs
