"""EfficientSAM3 RepViT-M's accuracy support: image reading, the best queries across prompts and COCO results.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from faster_coco_eval.core import mask as mask_util

# Masks encoded at once, which bounds the column-major copy that RLE encoding reads.
MASK_CHUNK = 32


def read_rgb(path: Path, record: dict) -> np.ndarray:
    """Decode an image to HWC uint8 RGB without applying its EXIF orientation, matching COCO's annotations."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    if image.shape[:2] != (record["height"], record["width"]):
        raise SystemExit(
            f"{path} is {image.shape[1]}x{image.shape[0]}, but its annotations say {record['width']}x{record['height']}"
        )

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class BestQueries:
    """One image's highest-scoring queries over every prompt, best first. An earlier prompt wins a tie."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.categories = np.zeros(0, np.int64)
        self._detections: np.ndarray | None = None
        self._masks: np.ndarray | None = None

    def add(self, category: int, detections: np.ndarray, mask_logits: np.ndarray) -> None:
        """Merge one prompt's detections [N, 6] and mask logits [N, H, W], copying only the masks that are kept."""
        scores = detections[:, 4]
        chosen = np.argsort(-scores, kind="stable")[: self.limit]
        if len(self.categories) == self.limit:
            chosen = chosen[scores[chosen] > self._detections[-1, 4]]
        if not len(chosen):
            return

        rows, masks = detections[chosen], mask_logits[chosen]
        categories = np.concatenate([self.categories, np.full(len(chosen), category)])
        if self._detections is not None:
            rows = np.concatenate([self._detections, rows])
            masks = np.concatenate([self._masks, masks])

        order = np.argsort(-rows[:, 4], kind="stable")[: self.limit]
        self.categories, self._detections, self._masks = categories[order], rows[order], masks[order]

    def selected(self) -> tuple[np.ndarray, np.ndarray]:
        return self._detections, self._masks


def coco_detections(instances: Any, categories: np.ndarray, image_id: int) -> list[dict]:
    """Convert restored Instances into COCO results with a box and an RLE mask."""
    rles = []
    for start in range(0, len(instances.masks), MASK_CHUNK):
        chunk = instances.masks[start : start + MASK_CHUNK]
        rles.extend(mask_util.encode(np.asfortranarray(chunk.transpose(1, 2, 0).astype(np.uint8))))

    return [
        {
            "image_id": image_id,
            "category_id": int(category),
            "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
            "score": float(score),
            "segmentation": rle,
        }
        for (x1, y1, x2, y2), score, category, rle in zip(
            instances.boxes, instances.scores, categories, rles, strict=True
        )
    ]


def coco_results(detections: list[dict], iou_type: str) -> list[dict]:
    """Return copies of the results with only the box or only the mask.

    COCO.loadRes takes each result's area from its box when it has one, which would sort masks into the
    small, medium and large ranges by box size.
    """
    dropped = "segmentation" if iou_type == "bbox" else "bbox"
    return [{key: value for key, value in result.items() if key != dropped} for result in detections]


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
