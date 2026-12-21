"""Provide quantize.py with DETR ResNet-101's ONNX region lookups and precision-annotation edits."""

from __future__ import annotations

from collections.abc import Collection, Sequence

import onnx
from onnx import helper

from utils import surgery_helpers as graph


def head_operations(lookup: graph.GraphIndex, outputs: Sequence[str]) -> list[onnx.NodeProto]:
    """Return every operation between the decoder's last LayerNorm and the outputs."""
    found: dict[str, onnx.NodeProto] = {}
    pending = list(outputs)
    while pending:
        node = lookup.producers.get(pending.pop())
        if node is None or node.name in found or node.op_type == "LayerNormalization":
            continue
        found[node.name] = node
        pending.extend(node.input)

    return list(found.values())


def _projection_operations(lookup: graph.GraphIndex, value: str, layout_ops: Collection[str]) -> list[onnx.NodeProto]:
    if value in lookup.constants:  # The first cross-attention's queries are a folded constant.
        return []

    node, layout = lookup.producers[value], []
    while node.op_type in layout_ops:
        layout.append(node)
        node = lookup.producers[node.input[0]]
    graph.require(node.op_type == "Add", f"expected the projection bias producing {value}")

    projection = graph.producer(lookup, graph.constant_operand(lookup, node)[0], "MatMul")
    operations = [projection, node, *layout]

    embedding = lookup.producers.get(projection.input[0])
    if embedding is not None and embedding.op_type == "Add" and len(set(embedding.input) & set(lookup.constants)) == 1:
        operations.append(embedding)

    return operations


def attention_operations(lookup: graph.GraphIndex, layout_ops: Collection[str]) -> list[onnx.NodeProto]:
    """Return every attention block's projections, head splits, scores, softmax, merge and output projection."""
    # AFE runs a layout op at global precision unless marked, so head splits and merges are marked too.
    # Split has eight outputs and cannot carry a mark, and its slices inherit their input precision.
    operations = []
    for softmax in [node for node in lookup.producers.values() if node.op_type == "Softmax"]:
        scale = graph.producer(lookup, softmax.input[0], "Mul")
        scores = graph.producer(lookup, scale.input[0], "Einsum")
        values = graph.sole_reader(lookup, softmax, "Einsum")
        split = graph.sole_reader(lookup, values, "Split")
        packed = lookup.users[split.output[0]][0]
        projection = graph.sole_reader(lookup, packed, "Conv")
        operations += [scores, scale, softmax, values, packed, projection]
        for value in (*scores.input, values.input[1]):
            operations += _projection_operations(lookup, value, layout_ops)

    return operations


def residual_operations(lookup: graph.GraphIndex) -> list[onnx.NodeProto]:
    operations = []
    for norm in [node for node in lookup.producers.values() if node.op_type == "LayerNormalization"]:
        operations.append(norm)
        source = lookup.producers[norm.input[0]]
        if source.op_type == "Add":  # The decoder's last LayerNorm reads the final layer's LayerNorm instead.
            operations.append(source)

    return operations


def ffn_operations(lookup: graph.GraphIndex) -> list[onnx.NodeProto]:
    """Return every feed-forward network (two Linear layers around a Relu feeding a residual Add)."""
    operations = []
    for relu in [node for node in lookup.producers.values() if node.op_type == "Relu"]:
        expand = lookup.producers[relu.input[0]]
        variables = [value for value in expand.input if value not in lookup.constants]
        linear = lookup.producers.get(variables[0]) if expand.op_type == "Add" and len(variables) == 1 else None
        if linear is None or linear.op_type != "MatMul":
            continue

        contract = graph.sole_reader(lookup, relu, "MatMul")
        reduce = graph.sole_reader(lookup, contract, "Add")
        if [reader.op_type for reader in lookup.users[reduce.output[0]] if reader is not None] == ["Add"]:
            operations += [linear, expand, relu, contract, reduce]

    return operations


def first_operations(lookup: graph.GraphIndex, value: str, layout_ops: Collection[str]) -> list[onnx.NodeProto]:
    operations = []
    for reader in lookup.users[value]:
        if reader is None:
            continue

        if reader.op_type in layout_ops:
            for output in reader.output:
                operations += first_operations(lookup, output, layout_ops)
        else:
            operations.append(reader)

    return operations


def annotate_precision(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Insert AnnotatePrecision nodes after each marked operation's output for AFE, in place."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            graph.require(len(node.output) == 1, f"one output to annotate at {node.name}")
            value = node.output[0]
            node.output[0] = f"{value}/unannotated"
            nodes.append(
                helper.make_node(
                    "AnnotatePrecision",
                    [node.output[0]],
                    [value],
                    name=f"{node.name}/AnnotatePrecision",
                    domain="ai.sima",
                    precision=marks[node.name],
                )
            )

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.opset_import.append(helper.make_opsetid("ai.sima", 1))
