"""Provide compile.py and quantize.py with DETR ResNet-101's MPK auditing, ONNX region lookups and precision-annotation
edits."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from pathlib import Path

import onnx
from model_utils.compile import audit_single_mla_mpk
from onnx import helper
from surgery import INPUT, INPUT_SHAPE, OUTPUT_SHAPES, OUTPUTS

from utils import surgery_helpers as graph

# MPK manifests record each public tensor's size in bytes. The MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [math.prod(OUTPUT_SHAPES[name]) * 4 for name in OUTPUTS]


def audit_mpk(archive: Path) -> None:
    """Require the whole network on one MLA segment, with no host code, and the converted graph's float32 interface.

    Every build profile ends in pass_through: the MPK returns the graph's float32 outputs unchanged.
    """
    audit_single_mla_mpk(archive, input_bytes=INPUT_BYTES, output_bytes=OUTPUT_BYTES, output_kernel="pass_through")


def head_operations(lookup: graph.GraphIndex, outputs: Sequence[str]) -> list[onnx.NodeProto]:
    """Every operation between the decoder's last LayerNorm and the two outputs."""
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
    """The Linear layer (MatMul, Add) that projects an attention's Q, K or V, the layout operations that split it into
    heads, and the position embedding it reads."""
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
    """Every attention block's Q, K and V projections, scores, softmax, weighted values, head merge and output
    projection.

    AFE runs a layout operation at the global precision unless it is marked, so the head split and merge inside a block
    are marked too. The Split has eight outputs and cannot carry a mark; its slices take the precision of their input.
    """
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
    """Every LayerNorm and the residual sum it normalizes."""
    operations = []
    for norm in [node for node in lookup.producers.values() if node.op_type == "LayerNormalization"]:
        operations.append(norm)
        source = lookup.producers[norm.input[0]]
        if source.op_type == "Add":  # The decoder's last LayerNorm reads the final layer's LayerNorm instead.
            operations.append(source)

    return operations


def ffn_operations(lookup: graph.GraphIndex) -> list[onnx.NodeProto]:
    """Every layer's feed-forward network: two Linear layers (MatMul, Add) around a Relu.

    The backbone's Relus read convolutions. The box head's MLP has the same shape as a feed-forward network, but
    its second Linear feeds a Relu rather than a residual sum.
    """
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
    """The operations that read value, looking through layout operations."""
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
    """Annotate each marked operation's output with its precision for AFE, in place."""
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
