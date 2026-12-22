"""Read ImageNet validation labels for RegNetY-800MF's accuracy.py."""

from __future__ import annotations

import json
from pathlib import Path


def validation_labels(dataset: Path, split: str, classes: int) -> dict[str, int]:
    labels = json.loads((dataset / "annotations" / f"labels_{split}.json").read_text(encoding="utf-8"))
    if len(labels["categories"]) != classes:
        raise ValueError(f"expected {classes} validation classes, found {len(labels['categories'])}")

    names = {image["id"]: f"{split}/{image['file_name']}" for image in labels["images"]}

    return {names[annotation["image_id"]]: annotation["category_id"] for annotation in labels["annotations"]}
