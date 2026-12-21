"""Provide convert.py with YOLO26n-pose's constant folding, export validation and ONNX head checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version


def fold_constants(path: Path, input_name: str, input_shape: list[int]) -> None:
    """Fold constant expressions in the exported ONNX graph using onnxsim."""
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={input_name: input_shape},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded YOLO26 export")

    onnx.save(model, path)


def validate_export(path: Path, interface: dict[str, list[int]]) -> None:
    """Require the expected opset, tensor names, float32 static shapes and self-contained storage."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(interface):
        raise ValueError(f"Expected input and output {list(interface)}, got {[value.name for value in values]}")

    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != interface[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def open_session(graph: Path) -> Any:
    """Open a CPU ONNX Runtime session capped to four threads for the conversion job."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4

    return ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])


def compare_heads(expected: dict[str, Any], actual: list[np.ndarray], *, rtol: float, atol: float) -> None:
    """Compare Ultralytics' one-to-one boxes, scores and raw keypoints with the three ONNX levels joined per role."""
    for key, levels in zip(("boxes", "scores", "kpts"), (actual[0:3], actual[3:6], actual[6:9]), strict=True):
        joined = np.concatenate([value.reshape(1, value.shape[1], -1) for value in levels], axis=2)
        reference = expected[key].numpy()
        if joined.shape != reference.shape or not np.isfinite(joined).all():
            raise ValueError(f"Unexpected or non-finite {key}: {joined.shape} vs {reference.shape}")

        np.testing.assert_allclose(joined, reference, rtol=rtol, atol=atol, err_msg=key)
