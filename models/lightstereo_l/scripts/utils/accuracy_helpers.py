"""Provide accuracy.py with Scene Flow stereo view loading.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

# Copied from models/lightstereo_s/scripts/utils/accuracy_helpers.py

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scene_flow import HEIGHT, WIDTH


def read_view(path: Path) -> np.ndarray:
    """One 960x540 view as HWC uint8 RGB, decoded as scene_flow.preprocess_image decodes it."""
    with Image.open(path) as source:
        view = np.asarray(source.convert("RGB"))
    if view.shape[:2] != (HEIGHT, WIDTH):
        raise ValueError(f"expected a {WIDTH}x{HEIGHT} view, found {view.shape[1]}x{view.shape[0]}: {path}")
    return view
