"""Provide accuracy.py with prompt asset I/O, COCO result formatting and COCOeval metric extraction.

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


def coco_rows(boxes: np.ndarray, image_id: int, categories: np.ndarray) -> np.ndarray:
    """Map source corners and name indices to COCO [image_id, x, y, w, h, score, category_id]."""
    x1, y1, x2, y2, scores, labels = boxes.astype(np.float64).T
    ids = np.full(len(boxes), image_id)

    return np.column_stack((ids, x1, y1, x2 - x1, y2 - y1, scores, categories[labels.astype(int)]))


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
