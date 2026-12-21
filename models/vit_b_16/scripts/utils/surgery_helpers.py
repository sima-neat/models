"""ONNX graph indexing and node replacement for ViT-B/16's surgery.py."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnx
from onnx import numpy_helper


@dataclass(frozen=True)
class GraphIndex:
    nodes: dict[str, onnx.NodeProto]
    weights: dict[str, onnx.TensorProto]
    consumers: dict[str, list[onnx.NodeProto]]


def index(model: onnx.ModelProto) -> GraphIndex:
    nodes = {node.name: node for node in model.graph.node}
    weights = {value.name: value for value in model.graph.initializer}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    return GraphIndex(nodes=nodes, weights=weights, consumers=consumers)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported ViT-B/16 graph: {message}")


def constant_array(graph: GraphIndex, name: str, context: str) -> np.ndarray:
    require(name in graph.weights, f"{context} has no constant {name}")

    return numpy_helper.to_array(graph.weights[name])


def only_consumer(graph: GraphIndex, value: str, op_type: str) -> onnx.NodeProto:
    readers = graph.consumers.get(value, [])
    require(len(readers) == 1 and readers[0].op_type == op_type, f"{value} does not feed one {op_type}")

    return readers[0]


def replace_nodes(
    model: onnx.ModelProto,
    anchor_name: str,
    replacements: list[onnx.NodeProto],
    removed: set[str],
) -> None:
    rebuilt = []
    for node in model.graph.node:
        if node.name == anchor_name:
            rebuilt.extend(replacements)
        if node.name not in removed:
            rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
