"""Provide convert.py with raw-head comparison against Ultralytics."""

from __future__ import annotations

from typing import Any

import numpy as np


def compare_heads(expected: dict[str, Any], actual: list[np.ndarray], *, rtol: float, atol: float) -> None:
    """Compare Ultralytics' one-to-one boxes and scores with the converted ONNX's three levels joined per role."""
    for key, levels in (("boxes", actual[:3]), ("scores", actual[3:])):
        joined = np.concatenate([value.reshape(1, value.shape[1], -1) for value in levels], axis=2)
        reference = expected[key].numpy()
        if joined.shape != reference.shape or not np.isfinite(joined).all():
            raise ValueError(f"Unexpected or non-finite {key}: {joined.shape} vs {reference.shape}")

        np.testing.assert_allclose(joined, reference, rtol=rtol, atol=atol, err_msg=key)
