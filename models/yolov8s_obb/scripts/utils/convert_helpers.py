"""Provide convert.py with YOLOv8s-obb constant folding, export validation, ORT session setup and head comparison."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version


def fold_constants(path: Path, input_name: str, input_shape: list[int]) -> None:
    """Fold constant ONNX expressions in place and validate the simplified graph."""
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={input_name: input_shape},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded YOLOv8s-obb export")

    onnx.save(model, path)


def validate_export(path: Path, interface: Mapping[str, list[int]]) -> None:
    """Require one self-contained float32 ONNX graph with the declared opset, inputs and outputs."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    values = [*model.graph.input, *model.graph.output]
    names = [value.name for value in values]
    if names != list(interface):
        raise ValueError(f"Expected the export's input and output {list(interface)}, got {names}")

    for value in values:
        tensor = value.type.tensor_type
        dtype = onnx.TensorProto.DataType.Name(tensor.elem_type)
        shape = [d.dim_value for d in tensor.shape.dim]
        if dtype != "FLOAT" or shape != interface[value.name]:
            raise ValueError(f"Expected FLOAT {interface[value.name]} for {value.name}, got {dtype} {shape}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def open_session(graph: Path):
    """Open a CPU ONNX Runtime session on graph with four intra-op threads."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])


def compare_heads(expected, actual, *, rtol: float, atol: float) -> None:
    """Compare Ultralytics' raw box and class logits and its angles with the three ONNX levels joined per role."""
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
