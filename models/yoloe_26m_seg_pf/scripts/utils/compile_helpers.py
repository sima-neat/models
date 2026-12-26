"""Provide compile.py and quantize.py with ONNX precision annotation, the MPK audit, fidelity pairing and package
output.

Copied from models/yoloe_26s_seg/scripts/utils/compile_helpers.py, for one component without prompt inputs, with its
interface read from the converted graph and the vocabulary shipped beside the MPK.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Collection, Sequence
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_registry.fetch import sha256_file
from model_utils.compile import audit_single_mla_mpk
from model_utils.onnx_graph import index_graph, shapes
from onnx import helper

# The MPK keeps the float32 interface of the converted graph: the image, then every head in output order.
FLOAT32_BYTES = 4
OUTPUT_KERNEL = "pass_through"
# Where the package ships the vocabulary: beside the MPK, in the component's folder.
VOCABULARY_PATH = "model/vocabulary.npz"
# Operations that move values without computing: a region ends at the first other operation that reads it.
LAYOUT_OPS = frozenset({"Reshape", "Transpose", "Slice", "Split", "Concat", "Tile", "Identity", "Expand"})


def graph_shapes(model: onnx.ModelProto) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """The graph's inputs and outputs with their shapes, in order."""
    return shapes(model.graph.input), shapes(model.graph.output)


def interface(inputs: dict[str, Sequence[int]], outputs: dict[str, Sequence[int]]) -> dict[str, Any]:
    """The MPK interface of a float32 graph with these inputs and outputs."""
    return {
        "input_bytes": {name: FLOAT32_BYTES * prod(shape) for name, shape in inputs.items()},
        "output_bytes": [FLOAT32_BYTES * prod(shape) for shape in outputs.values()],
        "output_kernel": OUTPUT_KERNEL,
    }


def audit_mpk(archive: Path, inputs: dict[str, Sequence[int]], outputs: dict[str, Sequence[int]]) -> None:
    """Require the whole model on one MLA segment and its converted graph's float32 interface."""
    audit_single_mla_mpk(archive, **interface(inputs, outputs))


def paired_outputs(
    outputs: dict[str, Sequence[int]], expected: Sequence[np.ndarray], executed: Sequence[np.ndarray]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pair the converted graph's NCHW outputs with the quantized graph's, which the Model Compiler returns
    channels-last in the same order, by output name."""
    if len(expected) != len(outputs) or len(executed) != len(outputs):
        raise RuntimeError(f"expected {len(outputs)} outputs, got {len(expected)} and {len(executed)}")

    pairs = {}
    for (name, shape), reference, candidate in zip(outputs.items(), expected, executed, strict=True):
        candidate = np.array(candidate)
        if reference.shape != tuple(shape) or candidate.shape != (shape[0], *shape[2:], shape[1]):
            raise RuntimeError(f"{name}: expected {shape} channels-last, got {reference.shape} and {candidate.shape}")
        pairs[name] = (reference, candidate.transpose(0, 3, 1, 2))

    return pairs


def graph_ancestors(model: onnx.ModelProto, outputs: Sequence[str], stops: Collection[str]) -> set[str]:
    """Return the names of the operations that compute outputs, stopping at the values in stops."""
    producers = index_graph(model).producers
    pending, found = list(outputs), set()

    while pending:
        value = pending.pop()
        if value in stops or value not in producers:
            continue

        node = producers[value]
        if node.name in found:
            continue

        found.add(node.name)
        pending.extend(node.input)

    return found


def annotate_precision(model: onnx.ModelProto, selected: set[str], *, layout_ops: Collection[str] = LAYOUT_OPS) -> None:
    """Mark the selected operations BF16 and their first non-layout readers INT8, in place."""
    users = index_graph(model).users

    def readers(value: str) -> list[onnx.NodeProto | None]:
        result: list[onnx.NodeProto | None] = []
        for user in users[value]:
            if user is not None and user.op_type in layout_ops and user.name not in selected:
                for output in user.output:
                    result.extend(readers(output))
            else:
                result.append(user)

        return result

    marks = dict.fromkeys(selected, "bfloat16")
    for node in model.graph.node:
        if node.name in selected:
            for output in node.output:
                for reader in readers(output):
                    if reader is not None and reader.name not in selected:
                        marks[reader.name] = "int8"

    rewritten = []
    for node in model.graph.node:
        rewritten.append(node)
        if node.name in marks:
            for i, value in enumerate(list(node.output)):
                node.output[i] = value + "/unannotated"
                rewritten.append(
                    helper.make_node(
                        "AnnotatePrecision",
                        [node.output[i]],
                        [value],
                        name=node.name + f"/AnnotatePrecision_{i}",
                        domain="ai.sima",
                        precision=marks[node.name],
                    )
                )

    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    model.opset_import.append(helper.make_opsetid("ai.sima", 1))


def annotated_precisions(graph: onnx.ModelProto) -> dict[str, str]:
    """The precision each AnnotatePrecision node gives the operation that produces its input, by operation name."""
    producers = {value: node.name for node in graph.graph.node for value in node.output}

    return {
        producers[node.input[0]]: helper.get_attribute_value(attribute).decode()
        for node in graph.graph.node
        if node.op_type == "AnnotatePrecision" and node.input[0] in producers
        for attribute in node.attribute
        if attribute.name == "precision"
    }


def save_outputs(output: Path, model_id: str, profile_id: str, archive: Path, vocabulary: Path) -> Path:
    """Copy the audited MPK and the vocabulary the application reads into output/model, and write
    compile-outputs.json beside the fidelity report."""
    destination = output / "model" / archive.name
    destination.parent.mkdir()
    shutil.copyfile(archive, destination)
    shipped = output / VOCABULARY_PATH
    shutil.copyfile(vocabulary, shipped)

    manifest = {
        "model_id": model_id,
        "build_profile_id": profile_id,
        "compile_invocation_id": profile_id,
        "outputs": [
            {
                "component_id": "model",
                "mpk_path": destination.relative_to(output).as_posix(),
                "mpk_sha256": sha256_file(destination)[0],
            }
        ],
        "runtime_files": [{"path": VOCABULARY_PATH, "sha256": sha256_file(shipped)[0]}],
    }
    manifest_path = output / "compile-outputs.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return manifest_path
