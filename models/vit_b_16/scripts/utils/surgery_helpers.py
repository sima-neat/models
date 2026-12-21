"""Low-level ONNX graph indexing, node replacement, and initializer pruning for ViT-B/16's surgery.py."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnx
from onnx import numpy_helper


@dataclass(frozen=True)
class GraphIndex:
    """Lookup tables for one ONNX graph's nodes, constant initializers, and tensor readers."""

    nodes: dict[str, onnx.NodeProto]
    weights: dict[str, onnx.TensorProto]
    consumers: dict[str, list[onnx.NodeProto]]


def index(model: onnx.ModelProto) -> GraphIndex:
    """Index nodes by name, initializers by name, and consumers by input tensor name."""
    nodes = {node.name: node for node in model.graph.node}
    weights = {value.name: value for value in model.graph.initializer}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    return GraphIndex(nodes=nodes, weights=weights, consumers=consumers)


def require(condition: bool, message: str) -> None:
    """Raise ValueError naming the mismatch when a graph assumption fails."""
    if not condition:
        raise ValueError(f"Unsupported ViT-B/16 graph: {message}")


def shapes(values) -> dict[str, list[int]]:
    """Map each ValueInfoProto's name to its list of static dimension sizes."""
    return {value.name: [dimension.dim_value for dimension in value.type.tensor_type.shape.dim] for value in values}


def constant_array(graph: GraphIndex, name: str, context: str) -> np.ndarray:
    """Read a required constant initializer as a NumPy array."""
    require(name in graph.weights, f"{context} has no constant {name}")

    return numpy_helper.to_array(graph.weights[name])


def only_consumer(graph: GraphIndex, value: str, op_type: str) -> onnx.NodeProto:
    """Return the sole consumer of value and require its operator type to match op_type."""
    readers = graph.consumers.get(value, [])
    require(len(readers) == 1 and readers[0].op_type == op_type, f"{value} does not feed one {op_type}")

    return readers[0]


def replace_nodes(
    model: onnx.ModelProto,
    anchor_name: str,
    replacements: list[onnx.NodeProto],
    removed: set[str],
) -> None:
    """Insert replacements at anchor_name and remove every node named in removed, mutating model in place."""
    rebuilt = []
    for node in model.graph.node:
        if node.name == anchor_name:
            rebuilt.extend(replacements)
        if node.name not in removed:
            rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)


def prune_initializers(model: onnx.ModelProto) -> None:
    """Drop initializers no remaining node reads, mutating model in place."""
    used = {name for node in model.graph.node for name in node.input}
    kept = [value for value in model.graph.initializer if value.name in used]

    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
