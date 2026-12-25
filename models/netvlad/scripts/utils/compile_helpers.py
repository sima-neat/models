"""Provide compile.py and quantize.py with NetVLAD's precision-hint insertion, ONNX reference, and MPK audit."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_utils.compile import read_mpk_manifest
from model_utils.onnx_graph import open_session
from surgery import DESCRIPTOR_DIM, INTERFACE

INPUT, OUTPUT = list(INTERFACE)
INPUT_SHAPE = INTERFACE[INPUT]
# MPK manifests record each public tensor's size in bytes. The MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [DESCRIPTOR_DIM * 4]


def annotate_precision(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Insert an AnnotatePrecision node after each marked operation's output for AFE, in place."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            value = node.output[0]
            node.output[0] = f"{value}/unannotated"
            nodes.append(
                onnx.helper.make_node(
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
    model.opset_import.append(onnx.helper.make_opsetid("ai.sima", 1))


def annotated_precisions(graph: onnx.ModelProto) -> list[str]:
    return [
        onnx.helper.get_attribute_value(attribute).decode()
        for node in graph.graph.node
        if node.op_type == "AnnotatePrecision"
        for attribute in node.attribute
        if attribute.name == "precision"
    ]


def onnx_reference(model: Path) -> Callable[[np.ndarray], np.ndarray]:
    session = open_session(model)
    return lambda image: session.run([OUTPUT], {INPUT: image})[0][0]


def write_fidelity_report(output_dir: Path, report: dict[str, Any]) -> None:
    (output_dir / "fidelity.json").write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def audit_mpk(archive: Path) -> None:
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

    # The last EV74 kernel converts the MLA's output back to float32, so the audit checks where the descriptor comes
    # from and its size rather than one kernel name.
    terminal = plugins[-1] if plugins else {}
    processor = str(terminal.get("processor", "")).upper()
    outputs = [node.get("size") for node in terminal.get("output_nodes", [])]
    if processor != "EV74" or outputs != OUTPUT_BYTES:
        raise RuntimeError(f"MPK output interface mismatch: {processor} returns output bytes {outputs}")
