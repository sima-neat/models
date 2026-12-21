"""Provide convert.py with SuperPoint Open upstream loading, ONNX export validation and upstream comparison."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from keypoints import decode
from model_registry.dependencies import require_onnx_opset_version


def validate_export(path: Path, interface: Mapping[str, list[int]]) -> None:
    """Require one self-contained float32 ONNX graph with the declared opset, inputs and outputs."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(interface):
        raise ValueError(f"Expected inputs and outputs {list(interface)}")

    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != interface[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def load_upstream(code: Path) -> Any:
    """Import upstream's superpoint_pytorch.py from the fetched file set."""
    spec = importlib.util.spec_from_file_location("superpoint_pytorch", code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def compare_with_reference(
    model: Any,
    image: np.ndarray,
    logits: np.ndarray,
    descriptors: np.ndarray,
    *,
    score_tolerance: float = 1e-4,
    score_atol: float = 1e-6,
    descriptor_tolerance: float = 1e-4,
) -> tuple[int, float]:
    """Require the keypoints decoded from the cut graph's raw heads to be upstream's, with its scores and
    descriptors."""
    import torch

    with torch.inference_mode():
        expected = model({"image": torch.from_numpy(image[None, None])})

    expected_keypoints = expected["keypoints"][0].numpy()
    threshold = model.conf.detection_threshold
    actual_keypoints, actual_scores, actual_descriptors = decode(logits[0], descriptors[0], threshold)
    count = len(expected_keypoints)
    if count == 0 or not np.array_equal(actual_keypoints, expected_keypoints):
        raise AssertionError(f"keypoints differ: {len(actual_keypoints)} decoded, {count} from upstream")

    np.testing.assert_allclose(
        actual_scores, expected["keypoint_scores"][0].numpy(), rtol=score_tolerance, atol=score_atol
    )
    error = float(np.abs(actual_descriptors - expected["descriptors"][0].numpy()).max())
    if error > descriptor_tolerance:
        raise AssertionError(f"descriptors differ by up to {error:.2e}")

    return count, error
