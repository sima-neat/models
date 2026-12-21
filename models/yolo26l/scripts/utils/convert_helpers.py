"""Provide convert.py with YOLO26l export folding, interface validation, and head comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version
from surgery import INPUT, INPUT_SHAPE, SOURCE_OUTPUT_SHAPES

# The export's interface, before surgery.py cuts it at the raw heads.
INTERFACE = {INPUT: INPUT_SHAPE, **SOURCE_OUTPUT_SHAPES}


def fold_constants(path: Path) -> None:
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={INPUT: INPUT_SHAPE},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded YOLO26 export")

    onnx.save(model, path)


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
        shape = [d.dim_value for d in tensor.shape.dim]
        if dtype != "FLOAT" or shape != INTERFACE[value.name]:
            raise ValueError(f"Expected FLOAT {INTERFACE[value.name]} for {value.name}, got {dtype} {shape}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def open_session(graph: Path) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4

    return ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])


def compare_heads(expected: dict[str, Any], actual: list[np.ndarray], *, rtol: float, atol: float) -> None:
    """Compare Ultralytics' one-to-one boxes and scores with the converted ONNX's three levels joined per role."""
    for key, levels in (("boxes", actual[:3]), ("scores", actual[3:])):
        joined = np.concatenate([value.reshape(1, value.shape[1], -1) for value in levels], axis=2)
        reference = expected[key].numpy()
        if joined.shape != reference.shape or not np.isfinite(joined).all():
            raise ValueError(f"Unexpected or non-finite {key}: {joined.shape} vs {reference.shape}")

        np.testing.assert_allclose(joined, reference, rtol=rtol, atol=atol, err_msg=key)
