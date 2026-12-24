"""Graph lookups, checks and an ONNX graph builder for YOLOE-26's surgery.py."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import onnx
from model_utils.onnx_graph import index_graph
from onnx import helper, numpy_helper


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported YOLOE-26 graph: {message}")


def require_interface(model: onnx.ModelProto, inputs: dict[str, list[int]], outputs: dict[str, list[int]]) -> None:
    """Require exactly these inputs and outputs, in order, with these static shapes."""

    def interface(values: Sequence[onnx.ValueInfoProto]) -> list[tuple[str, list[int]]]:
        return [(value.name, [d.dim_value for d in value.type.tensor_type.shape.dim]) for value in values]

    actual = interface(model.graph.input), interface(model.graph.output)
    require(actual == (list(inputs.items()), list(outputs.items())), f"interface {actual}")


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

    def input(self, name: str, op_type: str, position: int, shape: Sequence[int]) -> np.ndarray:
        """The constant at an input position of the named operation, with this shape."""
        node = self.node(name, op_type)
        value = self.constants.get(node.input[position]) if position < len(node.input) else None
        require(value is not None and list(value.shape) == list(shape), f"{name}: input {position} is not {shape}")
        return value

    def attribute(self, name: str, op_type: str, attribute: str) -> object:
        node = self.node(name, op_type)
        values = {item.name: helper.get_attribute_value(item) for item in node.attribute}
        require(attribute in values, f"{name}: no attribute {attribute}")
        return values[attribute]


class GraphBuilder:
    """Collects the operations and constants of a new graph, naming each value after the operation producing it."""

    def __init__(self, prefix: str):
        self.prefix = prefix
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: list[onnx.TensorProto] = []

    def constant(self, name: str, value: np.ndarray) -> str:
        full_name = f"{self.prefix}/{name}"
        self.initializers.append(numpy_helper.from_array(np.ascontiguousarray(value), full_name))
        return full_name

    def op(
        self, op_type: str, inputs: Sequence[str], name: str, outputs: int | Sequence[str] = 1, **attributes: object
    ) -> list[str]:
        """Add one operation and return its output values: named after it, or the names given."""
        full_name = f"{self.prefix}/{name}"
        values = [f"{full_name}_output_{index}" for index in range(outputs)] if isinstance(outputs, int) else outputs
        self.nodes.append(helper.make_node(op_type, list(inputs), list(values), name=full_name, **attributes))

        return list(values)

    def model(
        self,
        inputs: dict[str, list[int]],
        outputs: dict[str, list[int]],
        produced: dict[str, str],
        opset: int,
        ir_version: int,
    ) -> onnx.ModelProto:
        """The finished float32 model, renaming the value produced for each output to that output's name."""
        renamed = {value: name for name, value in produced.items()}
        for node in self.nodes:
            node.output[:] = [renamed.get(value, value) for value in node.output]
            node.input[:] = [renamed.get(value, value) for value in node.input]

        graph = helper.make_graph(
            self.nodes,
            self.prefix.strip("/"),
            [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in inputs.items()],
            [helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape) for name, shape in outputs.items()],
            self.initializers,
        )

        return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=ir_version)
