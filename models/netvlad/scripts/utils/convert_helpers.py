"""Provide convert.py with NetVLAD checkpoint validation and reference descriptor math."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from surgery import INTERFACE, NORM_EPS


def validate_state(state: dict[str, Any], expected_shapes: Mapping[str, tuple[int, ...]]) -> None:
    shapes = {name: tuple(value.shape) for name, value in state.items() if not name.startswith("encoder.")}
    if shapes != dict(expected_shapes):
        raise ValueError(f"Unexpected NetVLAD checkpoint tensors: {shapes}")


def l2_normalize(value: np.ndarray, axis: int) -> np.ndarray:
    return value / np.maximum(np.linalg.norm(value, axis=axis, keepdims=True), NORM_EPS)


def reference_descriptor(
    features: np.ndarray, centroids: np.ndarray, assignment: np.ndarray, wpca_weight: np.ndarray, wpca_bias: np.ndarray
) -> np.ndarray:
    """Compute Patch-NetVLAD's NetVLAD forward and WPCA projection for one (C, H, W) conv5_3 map."""
    local = l2_normalize(features.reshape(features.shape[0], -1).astype(np.float64), axis=0)
    logits = assignment.reshape(len(centroids), -1).astype(np.float64) @ local
    soft = np.exp(logits - logits.max(axis=0))
    soft /= soft.sum(axis=0)

    vlad = np.stack(
        [((local - centroids[cluster, :, None]) * soft[cluster]).sum(axis=1) for cluster in range(len(centroids))]
    )
    vlad = l2_normalize(l2_normalize(vlad, axis=1).ravel(), axis=0)

    return l2_normalize(wpca_weight.reshape(len(wpca_bias), -1) @ vlad + wpca_bias, axis=0)


def compare_descriptors(expected: np.ndarray, actual: np.ndarray, *, min_cosine: float, atol: float) -> float:
    if actual.shape != tuple(INTERFACE["descriptor"]) or not np.isfinite(actual).all():
        raise ValueError(f"Unexpected or non-finite descriptor: {actual.shape}")

    actual = actual[0].astype(np.float64)
    cosine = float(np.dot(expected, actual) / (np.linalg.norm(expected) * np.linalg.norm(actual)))
    if cosine < min_cosine:
        raise ValueError(f"Descriptor cosine similarity {cosine:.6f} is below {min_cosine}")

    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, err_msg="descriptor")

    return cosine
