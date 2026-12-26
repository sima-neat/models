"""RT-DETRv2 R50vd-m's accuracy support: RGB decoding, COCO rows and COCOeval metric extraction."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def read_rgb(path: Path, record: dict) -> np.ndarray:
    """Original RGB pixels, never pre-resized before the measured native pipeline."""
    with Image.open(io.BytesIO(path.read_bytes())) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()

    if rgb.shape[:2] != (record["height"], record["width"]):
        raise SystemExit(
            f"{path} is {rgb.shape[1]}x{rgb.shape[0]}, but its annotations say {record['width']}x{record['height']}"
        )

    return rgb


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
