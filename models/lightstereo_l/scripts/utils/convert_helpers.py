"""Generate synthetic stereo frames, run ONNX Runtime, and check disparity parity for convert.py."""

# Copied from models/lightstereo_s/scripts/utils/convert_helpers.py

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def synthetic_frame(seed: int, height: int, width: int, max_disp: int) -> np.ndarray:
    """A normalized noise frame, [left | right], whose right view is the left one shifted left by a seeded
    disparity, as a rectified pair."""
    random = np.random.RandomState(seed)
    left = random.normal(0, 1, [1, 3, height, width]).astype(np.float32)
    return np.concatenate([left, np.roll(left, -random.randint(1, max_disp), axis=3)], axis=3)


def open_session(graph: Path) -> Any:
    """Open a four-thread CPU ONNX Runtime session for graph."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])


def compare_disparity(expected: np.ndarray, actual: np.ndarray, tolerance_pixels: float) -> float:
    """Return the largest disparity difference in pixels, failing on a shape change, NaN or excess error."""
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError(f"Unexpected or non-finite disparity: {actual.shape} vs {expected.shape}")
    error = float(np.abs(actual - expected).max())
    if error > tolerance_pixels:
        raise ValueError(f"ONNX disparity differs from PyTorch by {error:.5f} px (limit {tolerance_pixels})")
    return error
