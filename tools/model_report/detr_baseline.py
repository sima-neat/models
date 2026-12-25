"""Share the host mechanics of the DETR-family FP32 baselines.

Each model's baseline_accuracy.py selects the images, runs the graphs, decodes, scores and saves. This module holds
the parts that do not depend on the model: the input stretch, the DETR decoder, the class's default limits and the loop
that reads images ahead.
"""

from __future__ import annotations

import contextlib
import inspect
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np

from . import log


def model_settings(model: Any) -> dict[str, Any]:
    """The detection limit and score threshold the class defaults to, as accuracy.py constructs it."""
    parameters = inspect.signature(model).parameters

    return {name: parameters[name].default for name in ("top_k", "score_threshold")}


def stretch(image: np.ndarray, width: int, height: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Stretch RGB pixels to the normalized NCHW input; OpenCV's bilinear resize stands in for Neat's."""
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    pixels = resized.astype(np.float32) / 255.0
    normalized = (pixels - np.ravel(mean)) / np.ravel(std)

    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])


def predict(
    accuracy: ModuleType,
    dataset_dir: Path,
    records: list[dict],
    prepare: Callable[[np.ndarray], np.ndarray],
    detect: Callable[[dict, np.ndarray], None],
) -> None:
    """Prepare accuracy.py's RGB images ahead on its worker threads and detect them in selection order."""
    image_dir = dataset_dir / accuracy.IMAGES

    def load_image(record: dict) -> np.ndarray:
        return prepare(accuracy.read_rgb(image_dir / record["file_name"], record))

    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            detect(record, image)

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")


def detr_decode(
    logits: np.ndarray,
    box_logits: np.ndarray,
    image_size: tuple[int, int],
    *,
    top_k: int,
    score_threshold: float,
) -> np.ndarray:
    """Rank one foreground class per query and map its normalized box onto the original image."""
    if not (np.isfinite(logits).all() and np.isfinite(box_logits).all()):
        raise ValueError("DETR returned non-finite logits")

    # The last class participates in the softmax but represents no object.
    probabilities = np.exp(logits[0] - logits[0].max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    labels = probabilities[:, :-1].argmax(axis=1)
    scores = probabilities[np.arange(len(labels)), labels]
    selected = np.argsort(-scores, kind="stable")[:top_k]
    selected = selected[scores[selected] >= score_threshold]

    # Scale the center and size directly, since both axes are stretched independently.
    boxes = 1 / (1 + np.exp(-box_logits[0, selected]))
    center, size = np.split(boxes, 2, axis=1)
    start = np.clip(center - size / 2, 0, 1) * image_size
    end = np.clip(center + size / 2, 0, 1) * image_size
    origin = np.floor(start + 0.5)
    extent = np.floor(end - start + 0.5)
    return np.column_stack((origin, origin + extent, scores[selected], labels[selected])).astype(np.float32)
