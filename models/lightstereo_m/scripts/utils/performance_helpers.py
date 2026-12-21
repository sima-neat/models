"""Provide performance.py with reproducible 720p Scene Flow pair loading."""

# Copied from models/lightstereo_s/scripts/utils/performance_helpers.py

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from model_inputs.frame import letterbox_to_720p, read_rgb


def load_inputs(dataset_dir: Path, test_list: str) -> tuple[str, np.ndarray, np.ndarray]:
    lines = (dataset_dir / test_list).read_text(encoding="utf-8").splitlines()
    pairs = [line.split()[:2] for line in lines if line.strip()]
    if not pairs:
        raise SystemExit(f"{dataset_dir / test_list} lists no pairs")

    left, right = random.Random(0).choice(pairs)

    # Scene Flow views have the frame's aspect ratio, so they fill it and the views stay rectified.
    left_rgb, right_rgb = (letterbox_to_720p(read_rgb(dataset_dir / view)) for view in (left, right))

    return left, left_rgb, right_rgb
