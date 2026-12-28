"""Fold static shapes and constants and validate the exported RAFT-Stereo ONNX graph for surgery.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from model_registry.dependencies import require_onnx_opset_version


def known_shapes(model: onnx.ModelProto) -> dict[str, list[int]]:
    """Return every tensor name whose inferred shape has all static dimensions."""
    inferred = onnx.shape_inference.infer_shapes(model).graph
    shapes = {}
    for value in [*inferred.value_info, *inferred.input, *inferred.output]:
        dims = value.type.tensor_type.shape.dim
        if dims and all(dim.HasField("dim_value") for dim in dims):
            shapes[value.name] = [dim.dim_value for dim in dims]
    return shapes


def fold_constants(path: Path, input_name: str, input_shape: list[int]) -> None:
    """Fold the export to a static graph. Should an exporter still write a Shape node of a tensor whose shape is
    known, it becomes a constant and the graph is folded again, until none is left."""
    from onnxsim import simplify

    model, valid = simplify(
        onnx.load(path), perform_optimization=False, overwrite_input_shapes={input_name: input_shape}
    )
    for _ in range(8):
        if not valid:
            raise RuntimeError("onnxsim could not validate the folded RAFT-Stereo export")
        shapes = known_shapes(model)
        replaced = 0
        for index, node in enumerate(model.graph.node):
            if node.op_type == "Shape" and node.input[0] in shapes:
                attributes = {item.name: onnx.helper.get_attribute_value(item) for item in node.attribute}
                value = shapes[node.input[0]][attributes.get("start", 0) : attributes.get("end")]
                constant = onnx.numpy_helper.from_array(np.asarray(value, np.int64))
                model.graph.node[index].CopyFrom(
                    onnx.helper.make_node("Constant", [], list(node.output), value=constant)
                )
                replaced += 1
        if not replaced:
            break
        model, valid = simplify(model, perform_optimization=False)
    onnx.save(model, path)


def validate_export(path: Path, interface: dict[str, list[int]], forbidden_ops: set[str], max_constants: int) -> None:
    """Require one self-contained float32 ONNX graph with the declared interface, ops, and constant budget."""
    model = onnx.load(path, load_external_data=False)
    onnx.checker.check_model(model)
    require_onnx_opset_version(model)
    values = [*model.graph.input, *model.graph.output]
    if [value.name for value in values] != list(interface):
        raise ValueError(f"Expected inputs and outputs {list(interface)}")
    for value in values:
        tensor = value.type.tensor_type
        if (
            tensor.elem_type != onnx.TensorProto.FLOAT
            or [d.dim_value for d in tensor.shape.dim] != interface[value.name]
        ):
            raise ValueError(f"Unexpected dtype or shape for {value.name}")
    if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
        raise ValueError("The export must be one self-contained ONNX file")
    unsupported = sorted({node.op_type for node in model.graph.node} & forbidden_ops)
    if unsupported:
        raise ValueError(f"The folded export still holds {unsupported}")
    constants = sum(int(np.prod(tensor.dims)) for tensor in model.graph.initializer)
    if constants > max_constants:
        raise ValueError(
            f"The folded export holds {constants} constant values, more than the network's "
            f"{max_constants}: a loop iteration was folded into constants"
        )
