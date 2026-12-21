"""SegFormer-B0's compile support: ONNX graph lookups and precision-hint insertion for quantize.py,
and MPK auditing, logits layout normalization and fidelity JSON writing for compile.py.

Only compile.py and quantize.py import this module. It never imports the Model Compiler.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from calibration import IMAGE_SIZE, INPUT
from model_utils.compile import read_mpk_manifest
from onnx import helper, numpy_helper

INPUT_SHAPE = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
CLASS_COUNT = 150
LOGITS_SHAPE = (1, CLASS_COUNT, IMAGE_SIZE // 4, IMAGE_SIZE // 4)
# MPK manifests record each public tensor's size in bytes. The MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [math.prod(LOGITS_SHAPE) * 4]


@dataclass
class GraphIndex:
    """Lookups over one ONNX graph, built once when locating precision regions."""

    constants: dict[str, np.ndarray]
    producers: dict[str, onnx.NodeProto]
    # A None reader marks a graph output.
    users: defaultdict[str, list[onnx.NodeProto | None]]


def require_graph(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Unsupported SegFormer graph: {message}")


def index_graph(model: onnx.ModelProto) -> GraphIndex:
    constants = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    producers, users = {}, defaultdict(list)

    for node in model.graph.node:
        for name in node.output:
            producers[name] = node
        for name in node.input:
            users[name].append(node)

    for value in model.graph.output:
        users[value.name].append(None)

    return GraphIndex(constants=constants, producers=producers, users=users)


def producer(graph: GraphIndex, value: str, kind: str) -> onnx.NodeProto:
    node = graph.producers.get(value)
    require_graph(node is not None and node.op_type == kind, f"expected {kind} producing {value}")

    return node


def sole_reader(graph: GraphIndex, node: onnx.NodeProto, kind: str) -> onnx.NodeProto:
    following = graph.users[node.output[0]]
    require_graph(
        len(following) == 1 and following[0] is not None and following[0].op_type == kind,
        f"expected private {node.name} -> {kind}",
    )

    return following[0]


def variable_inputs(graph: GraphIndex, node: onnx.NodeProto) -> list[str]:
    return [value for value in node.input if value and value not in graph.constants]


def source_operation(graph: GraphIndex, value: str, layout_ops: set[str]) -> onnx.NodeProto | None:
    """The operation that computes value, looking back through layout operations."""
    node = graph.producers.get(value)
    while node is not None and node.op_type in layout_ops:
        node = graph.producers.get(node.input[0])

    return node


def first_operations(graph: GraphIndex, value: str, layout_ops: set[str]) -> list[onnx.NodeProto]:
    """The operations that read value, looking through layout operations."""
    operations = []
    for reader in graph.users[value]:
        if reader is None:
            continue

        if reader.op_type in layout_ops:
            for output in reader.output:
                operations += first_operations(graph, output, layout_ops)
        else:
            operations.append(reader)

    return operations


def int8_mark_target(graph: GraphIndex, reader: onnx.NodeProto) -> onnx.NodeProto:
    """The operation whose result an INT8 mark follows, for an operation that reads a region.

    A Linear layer is exported as a MatMul and a bias Add, and AFE fuses the two only when no mark separates them (its
    clean-up of marks inside a Linear layer skips 3D inputs), so the mark follows the bias.
    """
    if reader.op_type == "MatMul" and len(variable_inputs(graph, reader)) == 1:
        following = graph.users[reader.output[0]]
        if (
            len(following) == 1
            and following[0] is not None
            and following[0].op_type == "Add"
            and len(variable_inputs(graph, following[0])) == 1
        ):
            return following[0]

    return reader


def annotate_precision(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Annotate each marked operation's output with its precision for AFE, in place."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            require_graph(len(node.output) == 1, f"one output to annotate at {node.name}")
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


def logits_to_nchw(outputs: Any) -> np.ndarray:
    """Return quantized logits in the ONNX NCHW order, whichever layout AFE returns."""
    logits = np.asarray(outputs[0], dtype=np.float64)
    if logits.shape == (1, *LOGITS_SHAPE[2:], CLASS_COUNT):
        logits = logits.transpose(0, 3, 1, 2)

    if logits.shape != LOGITS_SHAPE:
        raise RuntimeError(f"unexpected logits shape {logits.shape}")

    return logits


def save_fidelity_report(report: dict[str, Any], output_dir: Path) -> Path:
    path = output_dir / "fidelity.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return path


def audit_mpk(archive: Path) -> None:
    """Require the whole network on one MLA segment, with no host code, and the declared interface."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU", "CPU"}]
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins:
        raise RuntimeError(
            f"invalid MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, host={len(host_plugins)}, "
            f"shared_objects={shared_objects}"
        )

    inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    if inputs != INPUT_BYTES:
        raise RuntimeError(f"MPK input interface mismatch: {inputs}")

    outputs = [node.get("size") for node in (plugins[-1] if plugins else {}).get("output_nodes", [])]
    if outputs != OUTPUT_BYTES:
        raise RuntimeError(f"MPK output interface mismatch: {outputs}")
