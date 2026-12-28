"""Provide convert.py with YOLOv8m-obb raw-head comparison against Ultralytics."""

from __future__ import annotations

import numpy as np


def compare_heads(expected, actual, *, rtol: float, atol: float) -> None:
    for key, levels in (("boxes", actual[:3]), ("scores", actual[3:6]), ("angle", actual[6:])):
        joined = np.concatenate([value.reshape(1, value.shape[1], -1) for value in levels], axis=2)
        if key == "angle":
            # Ultralytics returns the angle in radians, while the ONNX keeps the logit Neat decodes.
            joined = decoded_angle(joined)

        reference = expected[key].numpy()
        if joined.shape != reference.shape or not np.isfinite(joined).all():
            raise ValueError(f"Unexpected or non-finite {key}: {joined.shape} vs {reference.shape}")

        np.testing.assert_allclose(joined, reference, rtol=rtol, atol=atol, err_msg=key)


def decoded_angle(logits):
    """Ultralytics' OBB angle in radians from its raw logit: (sigmoid(logit) - 1/4) * pi."""
    return (1 / (1 + np.exp(-logits)) - 0.25) * np.pi
