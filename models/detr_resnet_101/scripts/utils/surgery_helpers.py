"""Provide surgery.py and quantize.py with lookups, pattern matching and edits over the DETR ONNX graph."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import onnx
from onnx import helper, numpy_helper


@dataclass
class GraphIndex:
    """Lookups over one ONNX graph, built once per rewrite."""

    shapes: dict[str, list[int]]
    constants: dict[str, np.ndarray]
    producers: dict[str, onnx.NodeProto]
    # A None reader marks a graph output.
    users: defaultdict[str, list[onnx.NodeProto | None]]


@dataclass
class Attention:
    """One exported attention block: the values it reads, its output projection and its shape."""

    # [1, heads, queries, dim], [1, heads, dim, keys] and [1, heads, keys, dim].
    q: str
    k: str
    v: str
    # The scalar the scores are multiplied by.
    factor: str
    # The output projection X @ weight + bias, with weight stored [in, out].
    weight: np.ndarray
    bias: str
    heads: int
    queries: int
    dim: int
    # The value the block computes, and the nodes that compute it from Q, K and V.
    output: str
    nodes: tuple[onnx.NodeProto, ...]


def index(model: onnx.ModelProto) -> GraphIndex:
    inferred = onnx.shape_inference.infer_shapes(model)
    values = (*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output)
    shapes = {value.name: shape(value) for value in values}
    constants = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    shapes.update({name: list(value.shape) for name, value in constants.items()})

    producers, users = {}, defaultdict(list)
    for node in model.graph.node:
        for name in node.output:
            producers[name] = node
        for name in node.input:
            users[name].append(node)
    for value in model.graph.output:
        users[value.name].append(None)

    return GraphIndex(shapes=shapes, constants=constants, producers=producers, users=users)


def shape(value: onnx.ValueInfoProto) -> list[int]:
    return [dimension.dim_value for dimension in value.type.tensor_type.shape.dim]


def attributes(node: onnx.NodeProto) -> dict[str, object]:
    return {attribute.name: helper.get_attribute_value(attribute) for attribute in node.attribute}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported DETR graph: {message}")


def producer(lookup: GraphIndex, value: str, kind: str) -> onnx.NodeProto:
    node = lookup.producers.get(value)
    require(node is not None and node.op_type == kind, f"expected {kind} producing {value}")

    return node


def sole_reader(lookup: GraphIndex, node: onnx.NodeProto, kind: str) -> onnx.NodeProto:
    following = lookup.users[node.output[0]]
    require(
        len(following) == 1 and following[0] is not None and following[0].op_type == kind,
        f"expected private {node.name} -> {kind}",
    )

    return following[0]


def constant_operand(lookup: GraphIndex, node: onnx.NodeProto) -> tuple[str, str]:
    """Return (variable input, constant input) of a binary node with exactly one constant operand."""
    first, second = node.input
    require((first in lookup.constants) != (second in lookup.constants), f"{node.name} needs one constant operand")

    return (second, first) if first in lookup.constants else (first, second)


def match_attention(lookup: GraphIndex, softmax: onnx.NodeProto) -> Attention:
    """Return the attention block around a score softmax, rejecting any block the NCHW rewrite does not cover."""
    require(attributes(softmax).get("axis", -1) in (-1, 3), f"last-axis softmax required at {softmax.name}")
    scale = producer(lookup, softmax.input[0], "Mul")
    require(sole_reader(lookup, scale, "Softmax") is softmax, "private score scale")
    scores, factor = constant_operand(lookup, scale)
    require(lookup.constants[factor].size == 1, f"scalar score scale at {scale.name}")
    qk = producer(lookup, scores, "MatMul")
    require(sole_reader(lookup, qk, "Mul") is scale, "private attention scores")
    pv = sole_reader(lookup, softmax, "MatMul")
    require(pv.input[0] == softmax.output[0], "probabilities must be the left PV operand")

    merge = sole_reader(lookup, pv, "Transpose")
    flatten = sole_reader(lookup, merge, "Reshape")
    projection = sole_reader(lookup, flatten, "MatMul")
    restore = sole_reader(lookup, projection, "Add")
    weight_name = projection.input[1]
    _, bias_name = constant_operand(lookup, restore)

    q, k = qk.input
    v = pv.input[1]
    require(len(lookup.shapes.get(q, [])) == 4 and min(lookup.shapes[q]) > 0, "static Q shape required")
    batch, heads, queries, dim = lookup.shapes[q]
    keys = lookup.shapes.get(k, [0, 0, 0, 0])[3]
    require(
        batch == 1 and lookup.shapes.get(k) == [1, heads, dim, keys] and lookup.shapes.get(v) == [1, heads, keys, dim],
        f"expected batch-one equal-head attention at {softmax.name}",
    )
    require(
        attributes(merge).get("perm") == [0, 2, 1, 3]
        and lookup.shapes.get(flatten.output[0]) == [1, queries, heads * dim],
        f"unexpected head merge at {merge.name}",
    )

    require(weight_name in lookup.constants, f"constant projection weight required at {projection.name}")
    weight, bias = lookup.constants[weight_name], lookup.constants[bias_name]
    channels = weight.shape[1]
    require(weight.shape[0] == heads * dim and bias.shape == (channels,), "projection shape mismatch")
    require(lookup.shapes.get(restore.output[0]) == [1, queries, channels], "restored sequence shape")

    return Attention(
        q=q,
        k=k,
        v=v,
        factor=factor,
        weight=weight,
        bias=bias_name,
        heads=heads,
        queries=queries,
        dim=dim,
        output=restore.output[0],
        nodes=(qk, scale, softmax, pv, merge, flatten, projection, restore),
    )


def splice(model: onnx.ModelProto, replacements: dict[str, list[onnx.NodeProto]], removed: set[str]) -> None:
    """Put each replacement where the node producing its output stands, and drop the nodes producing removed values."""
    nodes = []
    for original in model.graph.node:
        nodes.extend(replacements.get(original.output[0], []))
        if original.output[0] not in removed:
            nodes.append(original)

    del model.graph.node[:]
    model.graph.node.extend(nodes)


def replace_uses(model: onnx.ModelProto, old: str, new: str) -> None:
    require(old not in {value.name for value in model.graph.output}, f"cannot bypass public output {old}")
    for node in model.graph.node:
        for position, value in enumerate(node.input):
            if value == old:
                node.input[position] = new


def prune_and_check(model: onnx.ModelProto) -> onnx.ModelProto:
    """Drop nodes and initializers that no longer reach a graph output, then re-infer and check every shape."""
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

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)

    return model


def validate_interface(
    model: onnx.ModelProto, input_shapes: dict[str, list[int]], output_shapes: dict[str, list[int]]
) -> None:
    inputs = {value.name: shape(value) for value in model.graph.input}
    outputs = {value.name: shape(value) for value in model.graph.output}
    require(inputs == input_shapes, f"unexpected input interface {inputs}")
    require(outputs == output_shapes, f"unexpected output interface {outputs}")


def require_folded(model: onnx.ModelProto) -> None:
    # convert.py folds the export with onnxsim. Matching relies on static shapes and constants.
    unfolded = sorted({node.op_type for node in model.graph.node} & {"Constant", "Shape"})
    require(not unfolded, f"source still has {unfolded} nodes; fold it with onnxsim first")
