"""Provide accuracy.py with Faster R-CNN's RGB decoding, COCO rows and COCOeval metric extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def read_rgb(path: Path, record: dict) -> np.ndarray:
    """Return the original RGB pixels, ignoring EXIF rotation as the COCO annotations do."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f"could not read {path}")

    if bgr.shape[:2] != (record["height"], record["width"]):
        raise SystemExit(
            f"{path} is {bgr.shape[1]}x{bgr.shape[0]}, but its annotations say {record['width']}x{record['height']}"
        )

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def coco_rows(boxes: np.ndarray, image_id: int) -> np.ndarray:
    """Convert float32 [x1, y1, x2, y2, score, category_id] boxes into COCO result rows."""
    x1, y1, x2, y2, scores, categories = boxes.T
    ids = np.full(len(boxes), image_id)

    return np.stack([ids, x1, y1, x2 - x1, y2 - y1, scores, categories], axis=1)


def coco_stats(scorer: Any, metrics: dict[str, str], max_detections: list[int]) -> dict[str, float]:
    """Return every declared metric by its COCOeval label. COCOeval reports -1 for an empty object-size range."""
    if list(scorer.params.maxDets) != max_detections:
        raise ValueError(f"expected COCOeval maxDets {max_detections}, got {scorer.params.maxDets}")

    labelled = scorer.stats_as_dict
    stats = {name: float(labelled[label]) for name, label in metrics.items()}

    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth objects to score for: {', '.join(empty)}")

    return stats
