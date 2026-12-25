"""Provide accuracy.py with prompt asset I/O, mask run-length encoding and COCOeval metric extraction.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from model_inputs.package import runtime_directory


def prompt_runtime_dirs(mpks: dict[str, Path], resources: Path | None) -> dict[str, Path]:
    return {
        "prompt_assets": runtime_directory(
            mpks["text_encoder"],
            resources,
            component="text_encoder",
            folder="prompt_assets",
            marker="tokenizer.json",
        )
    }


def save_prompt_embeddings(path: Path, prompt_embeddings: Any, categories: np.ndarray) -> None:
    np.savez(
        path,
        text_embeddings=prompt_embeddings.vectors[None],
        prompt_mask=prompt_embeddings.mask[None],
        category_ids=categories,
    )


def run_lengths(region: np.ndarray, top: int, left: int, height: int, width: int) -> list[int]:
    """Uncompressed COCO RLE counts (column-major, background first) of an image that is zero outside region.

    Copied from models/yolo26s_seg/scripts/utils/accuracy_helpers.py.
    """
    padded = np.zeros(region.shape[1] * height + 2, dtype=bool)
    padded[1:-1].reshape(region.shape[1], height)[:, top : top + region.shape[0]] = region.T
    changes = np.flatnonzero(padded[1:] != padded[:-1]) + left * height

    # A run that reaches the last pixel already ends at width * height.
    if not changes.size or changes[-1] < width * height:
        changes = np.append(changes, width * height)

    return np.diff(changes, prepend=0).tolist()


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
