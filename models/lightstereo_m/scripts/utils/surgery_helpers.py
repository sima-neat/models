"""Fold constants and validate the exported LightStereo ONNX graph for surgery.py."""

# Copied from models/lightstereo_s/scripts/utils/surgery_helpers.py

from __future__ import annotations

from pathlib import Path

import onnx
from model_registry.dependencies import require_onnx_opset_version


def fold_constants(path: Path, input_name: str, input_shape: list[int]) -> None:
    """Fold static constants in the exported ONNX graph without running graph optimizations."""
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path),
        perform_optimization=False,
        overwrite_input_shapes={input_name: input_shape},
        dynamic_input_shape=False,
    )
    if not valid:
        raise RuntimeError("onnxsim could not validate the folded LightStereo export")
    onnx.save(model, path)


def validate_export(path: Path, interface: dict[str, list[int]], forbidden_ops: set[str]) -> None:
    """Require one self-contained float32 ONNX graph with the declared interface and no forbidden operators."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(interface):
        input_name, output_name = interface
        raise ValueError(f"Expected input {input_name} and output {output_name} in that order")
    for value in values:
        tensor = value.type.tensor_type
        shape = [d.dim_value for d in tensor.shape.dim]
        if tensor.elem_type != onnx.TensorProto.FLOAT or shape != interface[value.name]:
            raise ValueError(f"Unexpected dtype or shape for {value.name}: {shape}")
    forbidden = sorted({node.op_type for node in model.graph.node} & forbidden_ops)
    if forbidden:
        raise ValueError(f"Export still holds operators the rewrite removes: {forbidden}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("The export must be one self-contained ONNX file")
