"""Provide surgery.py with ONNX graph validation, renaming, pruning and constant folding."""

from __future__ import annotations

from collections.abc import Iterable

import onnx


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported YOLO11x graph: {message}")


def shapes(values: Iterable[onnx.ValueInfoProto]) -> dict[str, list[int]]:
    return {value.name: [dimension.dim_value for dimension in value.type.tensor_type.shape.dim] for value in values}


def rename_value(model: onnx.ModelProto, old: str, new: str) -> None:
    """Rename every node input and output reference from old to new in place."""
    for node in model.graph.node:
        for values in (node.input, node.output):
            for index, value in enumerate(values):
                if value == old:
                    values[index] = new


def prune(model: onnx.ModelProto) -> None:
    """Drop nodes and initializers that no longer reach a graph output, editing model in place."""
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


def fold_constants(model: onnx.ModelProto, input_shapes: dict[str, list[int]]) -> onnx.ModelProto:
    """Fold static values into initializers with onnxsim and return a new graph, or reject it if any remain."""
    # Compiler-specific constant folding belongs with the graph cut, not the upstream conversion.
    if any(node.op_type in {"Constant", "Shape"} for node in model.graph.node):
        # compile.py imports surgery.py for its constants, so onnxsim loads only when conversion folds a graph.
        from onnxsim import simplify

        model, valid = simplify(model, perform_optimization=False, overwrite_input_shapes=input_shapes)
        require(valid, "onnxsim could not validate constant folding")

    unfolded = sorted({node.op_type for node in model.graph.node} & {"Constant", "Shape"})
    require(not unfolded, f"heads still depend on {unfolded} nodes after constant folding")

    return model
