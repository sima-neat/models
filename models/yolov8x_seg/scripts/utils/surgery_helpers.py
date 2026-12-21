"""Provide surgery.py with YOLOv8x-seg ONNX graph checks, renaming, pruning, folding and finalization."""

from __future__ import annotations

from collections.abc import Sequence

import onnx


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported YOLOv8x-seg graph: {message}")


def shapes(values) -> dict[str, list[int]]:
    return {value.name: [dimension.dim_value for dimension in value.type.tensor_type.shape.dim] for value in values}


def rename_value(model: onnx.ModelProto, old: str, new: str) -> None:
    """Rename one tensor across every node input and output in place."""
    for node in model.graph.node:
        for values in (node.input, node.output):
            for index, value in enumerate(values):
                if value == old:
                    values[index] = new


def prune(model: onnx.ModelProto) -> None:
    """Drop nodes and initializers that no longer reach a graph output, in place."""
    needed = {value.name for value in model.graph.output}
    kept = []
    for node in reversed(model.graph.node):
        if any(name in needed for name in node.output):
            kept.append(node)
            needed.update(node.input)

    del model.graph.node[:]
    model.graph.node.extend(reversed(kept))

    initializers = [value for value in model.graph.initializer if value.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)


def fold_constants(model: onnx.ModelProto, input_name: str, input_shape: Sequence[int]) -> onnx.ModelProto:
    """Return the cut model with its static-value computation folded into initializers.

    Folding belongs with the cut, so convert.py checks the export as Ultralytics wrote it.
    """
    del model.graph.value_info[:]
    if any(node.op_type in {"Constant", "Shape"} for node in model.graph.node):
        from onnxsim import simplify

        model, valid = simplify(
            model, perform_optimization=False, overwrite_input_shapes={input_name: list(input_shape)}
        )
        require(valid, "onnxsim could not validate constant folding")

    unfolded = sorted({node.op_type for node in model.graph.node} & {"Constant", "Shape"})
    require(not unfolded, f"heads still depend on {unfolded} nodes after constant folding")

    return model


def finalize_graph(model: onnx.ModelProto) -> onnx.ModelProto:
    """Verify no static-value nodes remain, re-infer shapes and check the finished graph."""
    unfolded = sorted({node.op_type for node in model.graph.node} & {"Constant", "Shape"})
    require(not unfolded, f"heads still depend on {unfolded} nodes after constant folding")

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)

    return model
