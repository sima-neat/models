"""Graph lookups and checks for YOLOE-26-seg-pf's surgery.py.

Copied from models/yoloe_26s_seg/scripts/utils/surgery_helpers.py, without the graph builder, which this cut does not
need, and with reads_through.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np
import onnx
from model_utils.onnx_graph import index_graph


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported YOLOE-26 graph: {message}")


def require_interface(model: onnx.ModelProto, inputs: dict[str, list[int]], outputs: dict[str, list[int]]) -> None:
    """Require exactly these inputs and outputs, in order, with these shapes; 0 stands for a dimension a run sets."""

    def interface(values: Sequence[onnx.ValueInfoProto]) -> list[tuple[str, list[int]]]:
        return [(value.name, [d.dim_value for d in value.type.tensor_type.shape.dim]) for value in values]

    actual = interface(model.graph.input), interface(model.graph.output)
    require(actual == (list(inputs.items()), list(outputs.items())), f"interface {actual}")


def reads_through(model: onnx.ModelProto, value: str, source: str, operations: Collection[str]) -> bool:
    """Whether value is computed from source by a chain of these operations, each reading the previous one's output
    as its first input."""
    producers = {output: node for node in model.graph.node for output in node.output}
    while value != source:
        node = producers.get(value)
        if node is None or node.op_type not in operations:
            return False
        value = node.input[0]

    return True


class Weights:
    """The constant inputs of a graph's operations, found by operation name and checked by type and shape."""

    def __init__(self, model: onnx.ModelProto):
        index = index_graph(model)
        self.nodes = {node.name: node for node in model.graph.node}
        self.constants = index.constants

    def node(self, name: str, op_type: str) -> onnx.NodeProto:
        node = self.nodes.get(name)
        require(node is not None and node.op_type == op_type, f"no {op_type} named {name}")
        return node

    def constant(self, name: str, op_type: str, shape: Sequence[int]) -> np.ndarray:
        """The one constant input of the named operation, with this shape."""
        node = self.node(name, op_type)
        found = [self.constants[value] for value in node.input if value in self.constants]
        require(len(found) == 1 and list(found[0].shape) == list(shape), f"{name}: no constant of shape {shape}")
        return found[0]
