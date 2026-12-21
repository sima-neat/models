"""Audit compiled MPKs, run ONNX fidelity references, write fidelity.json and annotate BF16 marks."""

# Copied from models/lightstereo_s/scripts/utils/compile_helpers.py

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from model_utils.compile import read_mpk_manifest
from model_utils.fidelity import fidelity_report
from onnx import helper
from scene_flow import INPUT, Pair, end_point_error
from surgery import INTERFACE, OUTPUT

# MPK manifests record each public tensor's size in bytes. The MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INTERFACE[INPUT]) * 4}
OUTPUT_BYTES = [math.prod(INTERFACE[OUTPUT]) * 4]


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
    outputs = [node.get("size") for node in plugins[-1].get("output_nodes", [])]
    if outputs != OUTPUT_BYTES:
        raise RuntimeError(f"MPK output interface mismatch: {outputs}")


def downstream_operations(graph: onnx.GraphProto, seeds: list[onnx.NodeProto]) -> list[onnx.NodeProto]:
    """Return every seed node and every operation reachable downstream from them, in graph order."""
    readers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for name in node.input:
            readers.setdefault(name, []).append(node)
    pending = list(seeds)
    names = {node.name for node in pending}
    while pending:
        for name in pending.pop().output:
            for reader in readers.get(name, []):
                if reader.name not in names:
                    names.add(reader.name)
                    pending.append(reader)
    return [node for node in graph.node if node.name in names]


def annotate_bf16(model: onnx.ModelProto, marked: set[str]) -> None:
    """Follow each marked operation with a BF16 AnnotatePrecision that keeps its output name, in place."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marked:
            (value,) = node.output
            node.output[0] = f"{value}/unannotated"
            nodes.append(
                helper.make_node(
                    "AnnotatePrecision",
                    [node.output[0]],
                    [value],
                    name=f"{node.name}/AnnotatePrecision",
                    domain="ai.sima",
                    precision="bfloat16",
                )
            )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.opset_import.append(helper.make_opsetid("ai.sima", 1))


def onnx_reference(source: Path, frames: np.ndarray) -> list[np.ndarray]:
    """Run the unmarked ONNX graph in ONNX Runtime on each NHWC calibration frame."""
    import onnxruntime as ort

    reference = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    return [
        reference.run([OUTPUT], {INPUT: frames[index : index + 1].transpose(0, 3, 1, 2)})[0].astype(np.float64)
        for index in range(len(frames))
    ]


def build_fidelity_report(
    model_id: str,
    profile_id: str,
    config: dict[str, Any],
    selected: list[Pair],
    truths: np.ndarray,
    expected: list[np.ndarray],
    actual: list[np.ndarray],
    logger: logging.Logger,
) -> dict[str, Any]:
    """Log per-pair ONNX and quantized Scene Flow EPE and assemble the fidelity report document."""
    compared = []
    scores: dict[str, list[float]] = {"ONNX": [], "quantized": []}
    for index, ((left, _, _), reference, candidate) in enumerate(zip(selected, expected, actual, strict=True)):
        compared.append({OUTPUT: (reference, candidate)})
        scores["ONNX"].append(end_point_error(reference, truths[index]))
        scores["quantized"].append(end_point_error(candidate, truths[index]))
        logger.info(
            "Fidelity %s: %.4f px from the ONNX; Scene Flow EPE %.3f px ONNX, %.3f px quantized",
            left,
            float(np.mean(np.abs(candidate - reference))),
            scores["ONNX"][-1],
            scores["quantized"][-1],
        )
    onnx_epe, quantized_epe = float(np.mean(scores["ONNX"])), float(np.mean(scores["quantized"]))
    logger.info(
        "Scene Flow EPE on the %d fidelity pairs: %.3f px ONNX, %.3f px quantized (%+.1f%%)",
        len(selected),
        onnx_epe,
        quantized_epe,
        100 * (quantized_epe / onnx_epe - 1),
    )
    return fidelity_report(
        model_id,
        profile_id,
        config,
        compared,
        reference="ONNX source (ONNX Runtime)",
        candidate="Quantized AFE graph (JAX execute)",
    )


def save_fidelity_report(output_dir: Path, report: dict[str, Any]) -> None:
    """Create output_dir and write fidelity.json."""
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "fidelity.json").write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
