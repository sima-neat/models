"""RF-DETR Medium's accuracy support: RGB decoding, COCO rows and COCOeval metric extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def read_rgb(path: Path, record: dict) -> np.ndarray:
    """Decode an original image to RGB as inference.py does, ignoring EXIF orientation like COCO's annotations."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    if image.shape[:2] != (record["height"], record["width"]):
        raise SystemExit(
            f"{path} is {image.shape[1]}x{image.shape[0]}, but its annotations say {record['width']}x{record['height']}"
        )

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def coco_rows(boxes: np.ndarray, image_id: int) -> np.ndarray:
    """Convert float32 [x1, y1, x2, y2, score, class_id] boxes into COCO result rows."""
    x1, y1, x2, y2, scores, labels = boxes.T
    ids = np.full(len(boxes), image_id)

    return np.stack([ids, x1, y1, x2 - x1, y2 - y1, scores, labels], axis=1)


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
