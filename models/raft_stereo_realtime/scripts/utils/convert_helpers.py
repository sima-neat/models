"""Generate synthetic stereo pairs, normalize inputs, run ONNX Runtime, and check parity for convert.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def stereo_pair(seed: int, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """A smooth seeded texture seen by two cameras, as HWC RGB in [0, 255]: a point at column x of the left view is at
    x - d in the right view, with a disparity d that grows from 8 px at the top of the image to 48 px at the bottom."""
    import torch
    import torch.nn.functional as F

    coarse = torch.from_numpy(np.random.default_rng(seed).uniform(0, 255, (1, 3, height // 8, (width + 64) // 8)))
    texture = F.interpolate(coarse, size=(height, width + 64), mode="bicubic", align_corners=False)[0].numpy()
    texture = texture.transpose(1, 2, 0).astype(np.float32)
    left = texture[:, :width]
    right = np.empty_like(left)
    for row in range(height):
        columns = np.arange(width, dtype=np.float32) + 8 + 40 * row / height
        for channel in range(3):
            right[row, :, channel] = np.interp(columns, np.arange(width + 64), texture[row, :, channel])
    return np.clip(left, 0, 255), np.clip(right, 0, 255)


def normalize(left: np.ndarray, right: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """The model input for one pair of HWC RGB views in [0, 255]: the side-by-side frame, ImageNet-normalized, NCHW."""
    frame = (np.concatenate([left, right], 1).astype(np.float32) / 255 - mean) / std
    return frame.transpose(2, 0, 1)[None].copy()


def open_session(graph: Path) -> Any:
    """Open a four-thread CPU ONNX Runtime session for graph."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])


def compare_disparity(expected: np.ndarray, actual: np.ndarray, tolerance_pixels: float) -> float:
    """Return the largest difference between the static graph's disparity and the iterative network's, in pixels."""
    if actual.shape != expected.shape:
        raise ValueError(f"Unexpected disparity shape {actual.shape}; expected {expected.shape}")
    if not np.isfinite(actual).all():
        raise ValueError("The exported disparity holds non-finite values")
    difference = float(np.max(np.abs(actual - expected)))
    if difference > tolerance_pixels:
        raise ValueError(f"The exported disparity differs from PyTorch by {difference:.3f} px")
    return difference
