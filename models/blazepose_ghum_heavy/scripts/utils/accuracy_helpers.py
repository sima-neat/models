"""Provide accuracy.py with COCO keypoint result formatting and metric extraction.

baseline_accuracy.py loads this module on a host, so it imports no PyNeat.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def person_category(categories: list[dict]) -> int:
    """Return the ID of COCO's one keypoint category."""
    ids = [record["id"] for record in categories]
    if len(ids) != 1:
        raise SystemExit(f"expected the single COCO person category, found {ids}")
    return ids[0]


def coco_row(image_id: int, category_id: int, keypoints: np.ndarray, score: float) -> dict[str, Any]:
    """Format one person's 17 image x, y and visibility rows as a COCO keypoint result."""
    return {
        "image_id": image_id,
        "category_id": category_id,
        "keypoints": keypoints.reshape(-1).tolist(),
        "score": score,
    }


def coco_stats(scorer: Any, metrics: dict[str, str], max_detections: list[int]) -> dict[str, float]:
    """Return every declared metric by its COCOeval label. COCOeval reports -1 for an empty object-size range."""
    if list(scorer.params.maxDets) != max_detections:
        raise ValueError(f"expected keypoints maxDets {max_detections}, got {scorer.params.maxDets}")

    labelled = scorer.stats_as_dict
    stats = {name: float(labelled[label]) for name, label in metrics.items()}

    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth people to score for: {', '.join(empty)}")

    return stats
