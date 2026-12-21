"""LightGlue's compile support: ONNX precision-hint plumbing, reference assignments, match overlap and MPK audit."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from calibration import INPUT_SHAPES, matches
from model_utils.compile import read_mpk_manifest
from surgery import assignment_matrix


def value_readers(model: onnx.ModelProto) -> dict[str, list[onnx.NodeProto]]:
    """Map each tensor value name in model to the list of nodes that read it."""
    readers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for node in model.graph.node:
        for value in node.input:
            readers[value].append(node)
    return readers


def first_operations(
    readers: dict[str, list[onnx.NodeProto]], value: str, layout_ops: set[str]
) -> list[onnx.NodeProto]:
    """The operations that read value, looking through layout operations."""
    operations = []
    for reader in readers[value]:
        if reader.op_type in layout_ops:
            for output in reader.output:
                operations.extend(first_operations(readers, output, layout_ops))
        else:
            operations.append(reader)
    return operations


def insert_precision_annotations(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Annotate each marked operation's output with its precision for the compiler, in place."""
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


def annotated_precisions(graph: onnx.ModelProto) -> Counter[str]:
    """How many operations the marked graph annotates at each precision."""
    return Counter(
        onnx.helper.get_attribute_value(attribute).decode()
        for node in graph.graph.node
        if node.op_type == "AnnotatePrecision"
        for attribute in node.attribute
        if attribute.name == "precision"
    )


def onnx_reference_assignments(
    source: Path, output_name: str, samples: list[dict[str, np.ndarray]]
) -> list[np.ndarray]:
    """Run the unmarked ONNX source on each channels-last sample and return its [KEYPOINTS, KEYPOINTS] assignments."""
    import onnxruntime as ort

    reference = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    assignments = []
    for inputs in samples:
        # The inputs are channels-last, as the compiler takes them, while the ONNX takes them channels-first.
        (output,) = reference.run(
            [output_name], {name: np.ascontiguousarray(value.transpose(0, 3, 1, 2)) for name, value in inputs.items()}
        )
        assignments.append(assignment_matrix(output))
    return assignments


def match_overlap(assignments: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """The overlap of the matches LightGlue extracts from each pair's two assignments, over every pair:
    |A & B| / sqrt(|A| |B|) for A and B the two sets of all pairs' matches."""
    shared = expected_count = actual_count = 0
    for expected, actual in assignments:
        expected_matches = {tuple(row) for row in matches(expected).tolist()}
        actual_matches = {tuple(row) for row in matches(actual).tolist()}
        shared += len(expected_matches & actual_matches)
        expected_count, actual_count = expected_count + len(expected_matches), actual_count + len(actual_matches)
    return shared / math.sqrt(expected_count * actual_count) if expected_count and actual_count else 0.0


def audit_mpk(archive: Path) -> dict[str, Any]:
    """Require one MLA plugin, no CPU plugins and the matcher's four float32 inputs."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = manifest.get("plugins", [])
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU", "CPU"}]
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins:
        raise RuntimeError(
            f"invalid MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, host={len(host_plugins)}, "
            f"shared_objects={shared_objects}"
        )
    public_inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    expected = {name: math.prod(shape) * 4 for name, shape in INPUT_SHAPES.items()}
    if public_inputs != expected:
        raise RuntimeError(f"MPK input interface mismatch: {public_inputs}")
    return {"elf": elfs[0], "mla_plugins": len(mla_plugins)}
