"""Provide surgery.py with low-level ONNX graph inspection, renaming, pruning, and constant folding."""

from __future__ import annotations

import onnx


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported YOLOX graph: {message}")


def shapes(values) -> dict[str, list[int]]:
    return {value.name: [dimension.dim_value for dimension in value.type.tensor_type.shape.dim] for value in values}


def rename_value(model: onnx.ModelProto, old: str, new: str) -> None:
    for node in model.graph.node:
        for values in (node.input, node.output):
            for index, value in enumerate(values):
                if value == old:
                    values[index] = new


def prune(model: onnx.ModelProto) -> None:
    """Drop nodes and initializers that no longer reach a graph output."""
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


def fold_static_controls(model: onnx.ModelProto, input_name: str, input_shape: list[int]) -> onnx.ModelProto:
    """Return the model with its static Slice and Resize controls folded and its data-dependent computation kept."""
    from onnxsim import simplify

    model, valid = simplify(model, perform_optimization=False, overwrite_input_shapes={input_name: input_shape})
    require(valid, "onnxsim could not validate constant folding")

    return model
