"""ONNX constant folding and export interface checks for DINOv3 ConvNeXt Large's surgery.py."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import onnx
from model_registry.dependencies import require_onnx_opset_version


def fold_constants(path: Path, input_name: str, input_shape: list[int]) -> None:
    """Fold static constants in the exported ONNX graph without running onnxsim's optimizer."""
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={input_name: input_shape},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded export")
    onnx.save(model, path)


def validate_export(
    path: Path,
    input_name: str,
    outputs: Sequence[str],
    interface: Mapping[str, list[int]],
) -> None:
    """Check the exported ONNX opset, input/output names, float32 static shapes, and self-contained weights."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(interface):
        raise ValueError(f"Expected the input {input_name} and the outputs {outputs}")
    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != interface[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}: {shape}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("The export must be one self-contained ONNX file")
