"""Provide convert.py with YOLOX-x export validation, ONNX Runtime sessions, and head comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version
from surgery import INPUT, INPUT_SHAPE, OUTPUTS, SOURCE_OUTPUT_SHAPES

# The export's interface, before surgery.py cuts it at the raw heads.
INTERFACE = {INPUT: INPUT_SHAPE, **SOURCE_OUTPUT_SHAPES}


def validate_export(path: Path) -> None:
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    values = [*model.graph.input, *model.graph.output]
    names = [value.name for value in values]
    if names != list(INTERFACE):
        raise ValueError(f"Expected the export's input and output {list(INTERFACE)}, got {names}")

    for value in values:
        tensor = value.type.tensor_type
        dtype = onnx.TensorProto.DataType.Name(tensor.elem_type)
        shape = [dimension.dim_value for dimension in tensor.shape.dim]
        if dtype != "FLOAT" or shape != INTERFACE[value.name]:
            raise ValueError(f"Expected FLOAT {INTERFACE[value.name]} for {value.name}, got {dtype} {shape}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion requires one self-contained ONNX file")


def open_session(graph: Path) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4

    return ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])


def compare_heads(expected: dict[str, np.ndarray], actual: list[np.ndarray], *, rtol: float, atol: float) -> None:
    """Compare each raw head of the official model with the converted ONNX's output of the same name."""
    for name, value in zip(OUTPUTS, actual, strict=True):
        reference = expected[name]
        if value.shape != reference.shape or not np.isfinite(value).all():
            raise ValueError(f"Unexpected or non-finite {name}: {value.shape} vs {reference.shape}")

        np.testing.assert_allclose(value, reference, rtol=rtol, atol=atol, err_msg=name)
