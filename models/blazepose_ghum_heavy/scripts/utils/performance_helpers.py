"""Provide performance.py with BlazePose GHUM Heavy 3D's 720p COCO person frame loader."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb


def load_inputs(dataset: Path, annotations: str, images_subdir: str, seed: int) -> tuple[Path, np.ndarray]:
    """Choose a seeded val2017 image with a labelled person, letterboxed into a 720p RGB frame."""
    coco = json.loads((dataset / annotations).read_text(encoding="utf-8"))
    labelled = sorted({annotation["image_id"] for annotation in coco["annotations"] if annotation["num_keypoints"]})
    if not labelled:
        raise SystemExit(f"{dataset / annotations} labels no person keypoints")

    file_names = {record["id"]: record["file_name"] for record in coco["images"]}
    image = dataset / images_subdir / file_names[random.Random(seed).choice(labelled)]
    return image, letterbox_to_720p(read_rgb(image))
