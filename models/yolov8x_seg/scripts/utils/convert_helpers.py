"""Provide convert.py with YOLOv8x-seg ONNX export checks and ONNX Runtime head comparisons."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version


def validate_export(path: Path, interface: Mapping[str, Sequence[int]]) -> None:
    """Verify the exported ONNX opset, tensor names, float dtypes, static shapes and self-contained initializers."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)

    values = [*model.graph.input, *model.graph.output]
    names = [value.name for value in values]
    if names != list(interface):
        raise ValueError(f"Expected the export's input and outputs {list(interface)}, got {names}")

    for value in values:
        tensor = value.type.tensor_type
        dtype = onnx.TensorProto.DataType.Name(tensor.elem_type)
        shape = [d.dim_value for d in tensor.shape.dim]
        if dtype != "FLOAT" or shape != list(interface[value.name]):
            raise ValueError(f"Expected FLOAT {list(interface[value.name])} for {value.name}, got {dtype} {shape}")

    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("This conversion workflow requires one self-contained ONNX file")


def open_session(graph: Path, *, intra_op_num_threads: int = 4) -> Any:
    """Open an ONNX Runtime CPU session bounded to the conversion job's thread budget."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_op_num_threads

    return ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])


def compare_heads(
    expected: Mapping[str, Any], actual: Sequence[np.ndarray], proto: np.ndarray, *, rtol: float, atol: float
) -> None:
    """Compare Ultralytics' raw heads, each with the converted ONNX's three levels joined, and the prototypes."""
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
