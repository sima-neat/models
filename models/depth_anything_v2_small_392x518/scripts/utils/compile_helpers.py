"""Annotate and inspect ONNX precision marks for compile.py and quantize.py."""

from __future__ import annotations

from collections import defaultdict

import onnx
from onnx import helper


def boundary_precision_marks(model: onnx.ModelProto, selected: set[str], layout_ops: set[str]) -> dict[str, str]:
    """Mark selected nodes bfloat16 and their first non-layout readers outside selected int8."""
    users = defaultdict(list)
    for node in model.graph.node:
        for value in node.input:
            users[value].append(node)

    def readers(value: str):
        for node in users[value]:
            if node.op_type in layout_ops and node.name not in selected:
                for output in node.output:
                    yield from readers(output)
            else:
                yield node

    marks = dict.fromkeys(selected, "bfloat16")
    for node in model.graph.node:
        if node.name in selected:
            for value in node.output:
                for reader in readers(value):
                    if reader.name not in selected:
                        marks[reader.name] = "int8"
    return marks


def annotate_precisions(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Annotate every output of each marked operation with its precision for AFE, in place."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            for index, value in enumerate(list(node.output)):
                node.output[index] = value + "/unannotated"
                nodes.append(
                    helper.make_node(
                        "AnnotatePrecision",
                        [node.output[index]],
                        [value],
                        name=node.name + f"/AnnotatePrecision_{index}",
                        domain="ai.sima",
                        precision=marks[node.name],
                    )
                )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.opset_import.append(helper.make_opsetid("ai.sima", 1))


def annotated_precisions(graph: onnx.ModelProto) -> dict[str, str]:
    """The precision each AnnotatePrecision node in graph gives the operation that produces its input, by name."""
    producers = {value: node.name for node in graph.graph.node for value in node.output}
    return {
        producers[node.input[0]]: helper.get_attribute_value(attribute).decode()
        for node in graph.graph.node
        if node.op_type == "AnnotatePrecision"
        for attribute in node.attribute
        if attribute.name == "precision"
    }
