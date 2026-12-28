"""Provide convert.py with raw-head comparison against official YOLOX."""

from __future__ import annotations

import numpy as np
from surgery import OUTPUTS


def compare_heads(expected: dict[str, np.ndarray], actual: list[np.ndarray], *, rtol: float, atol: float) -> None:
    """Compare each raw head of the official model with the converted ONNX's output of the same name."""
    for name, value in zip(OUTPUTS, actual, strict=True):
        reference = expected[name]
        if value.shape != reference.shape or not np.isfinite(value).all():
            raise ValueError(f"Unexpected or non-finite {name}: {value.shape} vs {reference.shape}")

        np.testing.assert_allclose(value, reference, rtol=rtol, atol=atol, err_msg=name)
