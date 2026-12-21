"""Index, match and splice the Depth Anything V2 Small ONNX graph for surgery.py."""

from __future__ import annotations

from collections import defaultdict

import onnx
from onnx import helper, numpy_helper


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"unexpected Depth Anything V2 graph: {message}")


def shapes(model: onnx.ModelProto) -> dict[str, list[int]]:
    values = (*model.graph.input, *model.graph.value_info, *model.graph.output)
    return {value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim] for value in values}


def match_attention_projections(model: onnx.ModelProto):
    """Match all twelve attention output projections in either Gemm or MatMul + Add form."""
    producers = {value: node for node in model.graph.node for value in node.output}
    users = defaultdict(list)
    for node in model.graph.node:
        for value in node.input:
            users[value].append(node)
    constants = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    tensor_shapes = shapes(model)
    matches = []
    for node in model.graph.node:
        if node.op_type == "Gemm" and ".attn.proj.bias" in node.input[-1]:
            attributes = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
            require(attributes == {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 0}, "attention Gemm")
            before = producers[node.input[0]]
            after = users[node.output[0]]
            require(len(after) == 1, "shared flattened attention projection")
            after = after[0]
            require(before.op_type == after.op_type == "Reshape", "attention projection reshapes")
            require(len(users[before.output[0]]) == 1, "shared flattened attention input")
            activation, weight_name, bias = before.input[0], node.input[1], node.input[2]
            replaced = (before.name, node.name, after.name)
        elif node.op_type == "Add" and any(".attn.proj.bias" in value for value in node.input):
            bias = next(value for value in node.input if ".attn.proj.bias" in value)
            value = next(value for value in node.input if value != bias)
            before = producers[value]
            require(before.op_type == "MatMul" and len(users[value]) == 1, "attention MatMul + bias")
            activation, weight_name = before.input
            require(tensor_shapes[activation] == [1, 1814, 384], "batched attention input")
            after = node
            replaced = (before.name, node.name)
        else:
            continue
        require(constants[weight_name].shape == (384, 384), "attention projection weights")
        require(constants[bias].shape == (384,), "attention projection bias")
        require(tensor_shapes[after.output[0]] == [1, 1814, 384], "attention projection output")
        matches.append((node, before, after, activation, constants[weight_name], bias, replaced))
    return matches


def replace_nodes(
    model: onnx.ModelProto, replacements: dict[str, list[onnx.NodeProto]], removed: set[str]
) -> onnx.ModelProto:
    """Splice replacement nodes into model in place, drop removed nodes, and re-infer shapes."""
    nodes = []
    for node in model.graph.node:
        if node.name in replacements:
            nodes.extend(replacements[node.name])
        elif node.name not in removed:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    return onnx.shape_inference.infer_shapes(model)
