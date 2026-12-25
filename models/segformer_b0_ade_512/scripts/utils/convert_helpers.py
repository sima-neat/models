"""Provide convert.py with SegFormer-B0's PyTorch/ONNX logits comparison."""

from __future__ import annotations

import numpy as np


def compare_logits(
    expected: np.ndarray,
    actual: np.ndarray,
    *,
    rtol: float,
    atol: float,
    min_class_agreement: float,
) -> None:
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError(f"Unexpected or non-finite logits: {actual.shape} vs {expected.shape}")

    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
    agreement = float(np.mean(actual.argmax(1) == expected.argmax(1)))
    if agreement < min_class_agreement:
        raise ValueError(f"ONNX and PyTorch agree on only {agreement:.4%} of pixel classes")
