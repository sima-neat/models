"""RF-DETR Seg Medium's accuracy support: RGB decoding, COCO result splitting and COCOeval metric extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError


def read_rgb(path: Path, record: dict) -> np.ndarray:
    """Decode an original image to RGB with Pillow without applying EXIF orientation, matching COCO's annotations."""
    try:
        with Image.open(path) as source:
            image = np.asarray(source.convert("RGB"))
    except (OSError, UnidentifiedImageError) as error:
        raise SystemExit(f"could not read image: {path} ({error})") from None

    if image.shape[:2] != (record["height"], record["width"]):
        raise SystemExit(
            f"{path} is {image.shape[1]}x{image.shape[0]}, but its annotations say {record['width']}x{record['height']}"
        )

    return image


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
