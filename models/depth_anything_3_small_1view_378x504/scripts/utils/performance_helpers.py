"""Provide performance.py with reproducible 720p NYU Depth V2 frame loading."""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/utils/performance_helpers.py

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb


def load_inputs(dataset_dir: Path, splits: tuple[str, ...]) -> tuple[Path, np.ndarray]:
    images = sorted(
        (path for split in splits for path in (dataset_dir / split).glob("rgb_*.jpg")),
        key=lambda path: int(path.stem.removeprefix("rgb_")),
    )
    if not images:
        raise SystemExit(f"{dataset_dir} has no NYU test images under {', '.join(splits)}")

    image = random.Random(0).choice(images)

    frame = letterbox_to_720p(read_rgb(image))

    return image, frame
