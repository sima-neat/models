"""Provide compile.py with SuperPoint interface checks, keypoint comparison and MPK audit."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnx
from keypoints import decode, sample_descriptors
from model_utils.compile import read_mpk_manifest
from surgery import INPUT, INPUT_SHAPE, OUTPUT_SHAPES

GATE_KEYPOINTS = 500
GATE_PIXELS = 2.0

# MPK manifests record each public tensor's size in bytes. The MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [math.prod(shape) * 4 for shape in OUTPUT_SHAPES.values()]
# INT8 builds pass the heads through, while BF16 builds cast them back to the float32 interface.
OUTPUT_KERNELS = {"pass_through", "cast_transform"}


def validate_source(path: Path) -> None:
    """Require the converted interface: one grayscale image in, the two raw heads out."""
    graph = onnx.load(str(path), load_external_data=False).graph
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in [*graph.input, *graph.output]
    }

    if shapes != {INPUT: INPUT_SHAPE, **OUTPUT_SHAPES}:
        raise ValueError(f"Unsupported SuperPoint graph: {shapes}")


def channels_first(outputs: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Name the quantized model's channels-last outputs by their shapes and return them channels-first."""
    named = {}

    for output in outputs:
        array = np.asarray(output, dtype=np.float32).transpose(0, 3, 1, 2)
        names = [name for name, shape in OUTPUT_SHAPES.items() if list(array.shape) == shape]
        if len(names) != 1:
            raise RuntimeError(f"unexpected quantized output shape: {np.shape(output)}")
        named[names[0]] = array

    if set(named) != set(OUTPUT_SHAPES):
        raise RuntimeError(f"quantized outputs are {sorted(named)}, expected {sorted(OUTPUT_SHAPES)}")

    return named


def keypoint_agreement(expected: dict[str, np.ndarray], actual: dict[str, np.ndarray]) -> tuple[float, float]:
    """Share of FP32's best keypoints the quantized model also finds within GATE_PIXELS, and the median cosine
    similarity of the two models' descriptors at those keypoints."""
    for name, values in actual.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f"quantized {name} contains non-finite values")

    reference, _, reference_descriptors = decode(*(expected[name][0] for name in OUTPUT_SHAPES), limit=GATE_KEYPOINTS)
    found, _, _ = decode(*(actual[name][0] for name in OUTPUT_SHAPES), limit=GATE_KEYPOINTS)

    if len(reference) == 0:
        raise RuntimeError("FP32 finds no keypoints in the gate image")

    if len(found) == 0:
        return 0.0, 0.0

    distance = np.linalg.norm(reference[:, None] - found[None], axis=2).min(axis=1)
    recall = float((distance <= GATE_PIXELS).mean())

    # The quantized descriptors are sampled at FP32's keypoints, so both describe the same points.
    sampled = sample_descriptors(reference, actual["descriptors"][0])
    similarity = float(np.median((sampled * reference_descriptors).sum(axis=1)))

    return recall, similarity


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

    terminal = plugins[-1] if plugins else {}
    kernel = str(terminal.get("config_params", {}).get("kernel", ""))
    outputs = [node.get("size") for node in terminal.get("output_nodes", [])]
    if kernel not in OUTPUT_KERNELS or outputs != OUTPUT_BYTES:
        raise RuntimeError(f"MPK output interface mismatch: kernel {kernel!r}, sizes {outputs}")
