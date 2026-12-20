#!/usr/bin/env python3
r"""Compile the converted NetVLAD ONNX into one Modalix MPK and measure its descriptor fidelity against it.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the ONNX the conversion wrote (step 4). $calibration is the pitts30k-cal archive that step
3 fetches, or a directory with at least 55 .jpg images under pitts30k/images/. It is both datasets: every build
calibrates on images 0 to 19 of a seeded shuffle, and fidelity compares images 50 to 54.

    python models/netvlad/scripts/compile.py \
        --model build/netvlad/onnx/model.onnx \
        --build-profile w8a8_mixed \
        --dataset "$calibration" \
        --fidelity-dataset "$calibration" \
        --output-dir build/netvlad/w8a8_mixed

w8a8_mixed stops unless the compiler ran the encoder's 12 convolutions before conv5_3 in INT8. It writes

    build/netvlad/w8a8_mixed/model/netvlad_w8a8_mixed_mpk.tar.gz
    build/netvlad/w8a8_mixed/fidelity.json

inference.py reads the model folder as the package, and the benchmarks take the MPK as --mpk.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.load.importers.general_importer import onnx_source
from calibration import load_images, prepare_calibration_data, select_images
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    read_mpk_manifest,
    temporary_build_dir,
)
from model_utils.fidelity import fidelity_report
from quantize import apply_mixed_precision, quantization_config
from surgery import DESCRIPTOR_DIM, ENCODER_CONFIG, INTERFACE

# Importing afe installs a root handler at WARNING, so the recipe logs through its own INFO logger.
LOG = logging.getLogger("netvlad.compile")
LOG.setLevel(logging.INFO)
MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "netvlad"
COMPONENT_ID = "model"
INPUT, OUTPUT = list(INTERFACE)
INPUT_SHAPE = INTERFACE[INPUT]
# MPK manifests record each public tensor's size in bytes; the MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [DESCRIPTOR_DIM * 4]
ENCODER_CONVOLUTIONS = sum(item != "M" for item in ENCODER_CONFIG)


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> tuple[Path, Any]:
    """Quantize and compile the converted graph for one build profile; return its audited MPK and quantized model."""
    if dataset is None:
        raise ValueError(
            "every build calibrates; pass the dataset-registry --dataset archive or an equivalent directory"
        )
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    # Checks the profile's bf16_regions before it returns the source unmarked.
    source_graph = onnx.load(source)
    marked = apply_mixed_precision(source_graph, profile_id)

    # Calibration takes the first images of the fidelity seed's shuffle, before the images fidelity compares.
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    sample_count = int(parameters["calibration_samples"])
    calibration_data = prepare_calibration_data(dataset, sample_count, INPUT, selection)

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)
    with temporary_build_dir() as build_dir:
        graph = source
        if marked is not source_graph:
            # A mixed build profile compiles a marked copy, so the converted graph stays as published.
            graph = build_dir / "model.onnx"
            onnx.save(marked, graph)
            marks = Counter(_annotated_precisions(marked))
            LOG.info("Marked %d encoder operations INT8 and conv5_3 BF16 (%d)", marks["int8"], marks["bfloat16"])
        importer = onnx_source(str(graph), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NCHW")
        loaded = load_model(importer, target=gen2_target)
        LOG.info("Quantizing %s with %d sample(s)", parameters["precision"], sample_count)
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization_config(parameters),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
        if marked is not source_graph:
            require_bf16_pooling(quantized)
        try:
            quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())
        except SystemExit as exc:
            # AFE reports a compile error by raising SystemExit without a code, which would exit with status 0.
            raise RuntimeError("the Model Compiler failed to compile the model; its log above names the layer") from exc
        compiled = find_one_mpk(build_dir / "mpk")
        # Audit before copying, so a rejected MPK never leaves the temporary build.
        audit_mpk(compiled)
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)
    return archive, quantized


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    (model,) = arguments.models
    fidelity = load_metadata(MODEL_DIR)["numerical_fidelity"]

    archive, quantized = compile_model(model, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)
    report = measure_fidelity(
        onnx_reference(model), quantized, arguments.fidelity_dataset, fidelity, arguments.build_profile
    )
    (arguments.output_dir / "fidelity.json").write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    LOG.info("Fidelity: %s", report["metrics"][0])
    return 0


def _annotated_precisions(graph: onnx.ModelProto) -> list[str]:
    """The precision of each AnnotatePrecision node in graph."""
    return [
        onnx.helper.get_attribute_value(attribute).decode()
        for node in graph.graph.node
        if node.op_type == "AnnotatePrecision"
        for attribute in node.attribute
        if attribute.name == "precision"
    ]


def require_bf16_pooling(quantized: Any) -> None:
    """Fail unless AFE ran exactly the encoder's convolutions before conv5_3 in INT8, as the marks ask."""
    # The quantized model keeps its network private, and AFE renames every node, so count by operation.
    counts = Counter(
        type(node.ir.operation).__name__
        for node in quantized._net.iter_nodes_recursive()
        if getattr(node.ir, "quant_config", None) is not None
        and node.ir.quant_config.quantization_precision.value == QuantizationPrecision.INT_8
    )
    LOG.info("INT8 operations: %s", dict(sorted(counts.items())))
    if counts["ConvAddActivationOp"] != ENCODER_CONVOLUTIONS - 1:
        raise RuntimeError(
            f"expected the encoder's {ENCODER_CONVOLUTIONS - 1} convolutions before conv5_3 in INT8, "
            f"found {dict(counts)}"
        )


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
    # The last EV74 kernel converts the MLA's output back to float32, so the audit checks where the descriptor comes
    # from and its size rather than one kernel name.
    terminal = plugins[-1] if plugins else {}
    processor = str(terminal.get("processor", "")).upper()
    outputs = [node.get("size") for node in terminal.get("output_nodes", [])]
    if processor != "EV74" or outputs != OUTPUT_BYTES:
        raise RuntimeError(f"MPK output interface mismatch: {processor} returns output bytes {outputs}")


def onnx_reference(model: Path) -> Callable[[np.ndarray], np.ndarray]:
    """The converted graph's descriptor of an NCHW image, in ONNX Runtime."""
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    return lambda image: session.run([OUTPUT], {INPUT: image})[0][0]


def measure_fidelity(
    reference: Callable[[np.ndarray], np.ndarray],
    candidate: Any,
    dataset: Path,
    config: dict[str, Any],
    profile_id: str,
) -> dict[str, Any]:
    """Compare the quantized graph's descriptors with the converted graph's on the declared images."""
    selection = config["selection"]
    names = select_images(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    compared = []
    for index, (name, sample) in enumerate(zip(names, load_images(dataset, names), strict=True), start=1):
        LOG.info("Fidelity image %d/%d: %s", index, len(names), name)
        expected = reference(sample.transpose(2, 0, 1)[None])
        outputs = candidate.execute(inputs={InputName(INPUT): sample[None]}, use_jax=True)
        compared.append({OUTPUT: (expected, np.asarray(outputs[0]).reshape(expected.shape))})
    return fidelity_report(
        MODEL_ID,
        profile_id,
        config,
        compared,
        reference="Converted NetVLAD ONNX (ONNX Runtime)",
        candidate="Quantized AFE graph (JAX execute)",
    )


if __name__ == "__main__":
    raise SystemExit(main())
