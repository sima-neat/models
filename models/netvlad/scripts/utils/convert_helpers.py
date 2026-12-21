"""Provide convert.py with NetVLAD checkpoint validation, ONNX export checks and reference descriptor math."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version
from surgery import INTERFACE, NORM_EPS


def validate_state(state: dict[str, Any], expected_shapes: Mapping[str, tuple[int, ...]]) -> None:
    """Require the vladv1 NetVLAD and 4096-D WPCA tensors surgery.py rebuilds, and no others besides VGG16."""
    shapes = {name: tuple(value.shape) for name, value in state.items() if not name.startswith("encoder.")}
    if shapes != dict(expected_shapes):
        raise ValueError(f"Unexpected NetVLAD checkpoint tensors: {shapes}")


def validate_export(path: Path) -> None:
    """Require one self-contained, constant-folded float32 ONNX graph with NetVLAD's declared interface."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(INTERFACE):
        raise ValueError("Expected input image and output descriptor")

    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != INTERFACE[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("NetVLAD compiles from one self-contained ONNX file")

    unfolded = sorted({node.op_type for node in model.graph.node} & {"Constant", "Shape"})
    if unfolded:
        raise ValueError(f"The export still computes static values with {unfolded}; fold it with onnxsim")


def l2_normalize(value: np.ndarray, axis: int) -> np.ndarray:
    return value / np.maximum(np.linalg.norm(value, axis=axis, keepdims=True), NORM_EPS)


def reference_descriptor(
    features: np.ndarray, centroids: np.ndarray, assignment: np.ndarray, wpca_weight: np.ndarray, wpca_bias: np.ndarray
) -> np.ndarray:
    """Patch-NetVLAD's NetVLAD forward and WPCA projection for one conv5_3 map (C, H, W), cluster by cluster."""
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
    """Return the cosine similarity of two descriptors after checking shape, finiteness and closeness."""
    if actual.shape != tuple(INTERFACE["descriptor"]) or not np.isfinite(actual).all():
        raise ValueError(f"Unexpected or non-finite descriptor: {actual.shape}")

    actual = actual[0].astype(np.float64)
    cosine = float(np.dot(expected, actual) / (np.linalg.norm(expected) * np.linalg.norm(actual)))
    if cosine < min_cosine:
        raise ValueError(f"Descriptor cosine similarity {cosine:.6f} is below {min_cosine}")

    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, err_msg="descriptor")

    return cosine
