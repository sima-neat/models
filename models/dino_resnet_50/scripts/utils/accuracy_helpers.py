"""Provide accuracy.py with ImageNet validation label loading and tiled cosine similarity.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def validation_labels(dataset: Path, split: str, classes: int) -> dict[str, int]:
    labels = json.loads((dataset / "annotations" / f"labels_{split}.json").read_text(encoding="utf-8"))
    if len(labels["categories"]) != classes:
        raise ValueError(f"expected {classes} validation classes, found {len(labels['categories'])}")

    names = {image["id"]: f"{split}/{image['file_name']}" for image in labels["images"]}

    return {names[annotation["image_id"]]: annotation["category_id"] for annotation in labels["annotations"]}


def similarities(queries: np.ndarray, unit: np.ndarray, tile: int) -> np.ndarray:
    result = np.empty((len(queries), len(unit)), dtype=np.float32)
    for start in range(0, len(unit), tile):
        result[:, start : start + tile] = np.einsum("ij,kj->ik", queries, unit[start : start + tile])

    return result
