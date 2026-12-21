"""Provide convert.py with YOLO26l-seg's ONNX Runtime head comparisons."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def compare_heads(
    expected: Mapping[str, Any], actual: Sequence[np.ndarray], proto: np.ndarray, *, rtol: float, atol: float
) -> None:
    """Compare Ultralytics' one-to-one heads, each with the converted ONNX's three levels joined, and the prototypes."""
    joined_heads = {
        key: np.concatenate([value.reshape(1, value.shape[1], -1) for value in levels], axis=2)
        for key, levels in zip(
            ("boxes", "scores", "mask_coefficient"), (actual[0:3], actual[3:6], actual[6:9]), strict=True
        )
    }
    joined_heads["proto"] = proto

    for key, value in joined_heads.items():
        reference = expected[key].numpy()
        if value.shape != reference.shape or not np.isfinite(value).all():
            raise ValueError(f"Unexpected or non-finite {key}: {value.shape} vs {reference.shape}")

        np.testing.assert_allclose(value, reference, rtol=rtol, atol=atol, err_msg=key)
