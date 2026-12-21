"""Provide accuracy.py with mask run-length encoding and COCOeval metric extraction.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def run_lengths(region: np.ndarray, top: int, left: int, height: int, width: int) -> list[int]:
    """Uncompressed COCO RLE counts (column-major, background first) of an image that is zero outside region."""
    padded = np.zeros(region.shape[1] * height + 2, dtype=bool)
    padded[1:-1].reshape(region.shape[1], height)[:, top : top + region.shape[0]] = region.T
    changes = np.flatnonzero(padded[1:] != padded[:-1]) + left * height

    # A run that reaches the last pixel already ends at width * height.
    if not changes.size or changes[-1] < width * height:
        changes = np.append(changes, width * height)

    return np.diff(changes, prepend=0).tolist()


def coco_stats(scorer: Any, metrics: Mapping[str, str], max_detections: Sequence[int]) -> dict[str, float]:
    """Return every declared metric by its COCOeval label. COCOeval reports -1 for an empty object-size range."""
    if list(scorer.params.maxDets) != list(max_detections):
        raise ValueError(f"expected COCOeval maxDets {list(max_detections)}, got {scorer.params.maxDets}")

    labelled = scorer.stats_as_dict
    stats = {name: float(labelled[label]) for name, label in metrics.items()}

    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth objects to score for: {', '.join(empty)}")

    return stats
