"""Provide surgery.py with YOLO26n-pose's ONNX graph checks, tensor renaming, pruning and final validation."""

from __future__ import annotations

import onnx


def require(condition: bool, message: str) -> None:
    """Raise ValueError naming the model when a graph expectation fails."""
    if not condition:
        raise ValueError(f"Unsupported YOLO26n-pose graph: {message}")


def shapes(values) -> dict[str, list[int]]:
    """Return static integer shapes keyed by tensor name for a sequence of ValueInfoProto entries."""
    return {value.name: [dimension.dim_value for dimension in value.type.tensor_type.shape.dim] for value in values}


def rename_value(model: onnx.ModelProto, old: str, new: str) -> None:
    """Rename a tensor across all node inputs and outputs in place."""
    for node in model.graph.node:
        for values in (node.input, node.output):
            for index, value in enumerate(values):
                if value == old:
                    values[index] = new


def prune(model: onnx.ModelProto) -> None:
    """Drop nodes and initializers in place that no longer reach a graph output."""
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


def finalize_graph(model: onnx.ModelProto) -> onnx.ModelProto:
    """Verify no unfolded constants remain, infer all shapes, run full checks and return the new model."""
    # convert.py folds the export with onnxsim, so the kept graph must hold no static-value computation.
    unfolded = sorted({node.op_type for node in model.graph.node} & {"Constant", "Shape"})
    require(not unfolded, f"heads still depend on {unfolded} nodes; fold the source with onnxsim first")

    del model.graph.value_info[:]
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(inferred, full_check=True)

    return inferred
