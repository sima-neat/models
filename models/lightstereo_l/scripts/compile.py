#!/usr/bin/env python3
r"""Compile the LightStereo-L ONNX that convert.py exported with surgery.py into one Modalix MPK, and measure its
disparity fidelity.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the ONNX the conversion wrote (step 4). $calibration is the scene-flow-cal .tar.gz archive
that step 3 fetches; the script reads no extracted directory. It is both datasets: the build shuffles the cal.txt pairs
with seed 42, calibrates on the first 16, and compares the quantized graph's disparity with the ONNX's on pairs 16 to
20, so cal.txt must list at least 21 pairs.

    python models/lightstereo_l/scripts/compile.py \
        --model build/lightstereo_l/onnx/model.onnx \
        --build-profile w8a8_mixed \
        --dataset "$calibration" \
        --fidelity-dataset "$calibration" \
        --output-dir build/lightstereo_l/w8a8_mixed

w8a8_mixed marks the read-out BF16 on a copy of the graph and stops unless both read-out softmaxes quantized BF16. It
writes

    build/lightstereo_l/w8a8_mixed/model/lightstereo_l_w8a8_mixed_mpk.tar.gz
    build/lightstereo_l/w8a8_mixed/fidelity.json

inference.py reads the model folder as the package, and the benchmarks take the MPK as --mpk.

Fidelity runs before the MLA compile, so a quantized graph that returns non-finite disparities stops the build early. It
is diagnostic: fidelity.json records the difference from the ONNX and scores both disparities against the pairs' true
disparity.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.load.importers.general_importer import onnx_source
from calibration import prepare_calibration_data, read_pairs, selected_pairs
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
from scene_flow import INPUT, end_point_error
from surgery import INTERFACE, OUTPUT

# Importing afe leaves the root logger at WARNING, so the recipe logs through its own INFO logger.
LOG = logging.getLogger("lightstereo_l.compile")
LOG.setLevel(logging.INFO)
MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "lightstereo_l"
COMPONENT_ID = "model"
# MPK manifests record each public tensor's size in bytes; the MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INTERFACE[INPUT]) * 4}
OUTPUT_BYTES = [math.prod(INTERFACE[OUTPUT]) * 4]


def compile_model(
    source: Path, output_dir: Path, profile_id: str, dataset: Path | None, fidelity_dataset: Path
) -> Path:
    """Quantize the converted graph for one build profile, measure its fidelity, then compile and audit its MPK."""
    if dataset is None:
        raise ValueError("every build calibrates; pass the dataset-registry --dataset")
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    fidelity = load_metadata(MODEL_DIR)["numerical_fidelity"]
    # Calibration takes the first pairs of the seeded order whose later span fidelity compares.
    seed = int(fidelity["selection"]["seed"])

    # Checks the profile's bf16_regions before it returns the source unmarked.
    marked = apply_mixed_precision(onnx.load(source), profile_id)
    marks = sum(node.op_type == "AnnotatePrecision" for node in marked.graph.node)

    with temporary_build_dir() as build_dir:
        graph = source
        if marks:
            # Fidelity runs the unmarked published graph in ONNX Runtime, so the marks go on a copy.
            graph = build_dir / "model-bf16-regions.onnx"
            onnx.save(marked, graph)
            LOG.info("Marked %d operations BF16 for %s", marks, parameters["bf16_regions"])
        del marked

        count = int(parameters["calibration_samples"])
        calibration_data = prepare_calibration_data(dataset, count, seed, INPUT)
        importer = onnx_source(
            str(graph), shape_dict={INPUT: tuple(INTERFACE[INPUT])}, layout="NCHW", flexible_batch_size=True
        )
        loaded = load_model(importer, target=gen2_target)
        LOG.info("Quantizing %s, calibrating on %d scene-flow cal pairs", parameters["precision"], count)
        try:
            quantized = loaded.quantize(
                calibration_data=calibration_data,
                quantization_config=quantization_config(parameters),
                model_name=f"{MODEL_ID}_{profile_id}",
                log_level=compiler_log_level(),
            )
        except SystemExit as error:
            # AFE reports a failed quantization or compile by raising SystemExit, which would exit with status 0.
            raise RuntimeError(f"Model Compiler failed to quantize {MODEL_ID} {profile_id}") from error
        if marks:
            _require_bf16_readout(quantized)

        LOG.info("Measuring numerical fidelity on %d pairs", fidelity["selection"]["samples"])
        report = measure_fidelity(source, quantized, fidelity_dataset, fidelity, profile_id)
        LOG.info("Fidelity: %s", report["metrics"][0])
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / "fidelity.json").write_text(
            json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        # The calibration frames and the float graph are released; collecting them lowers the compile's peak memory.
        del calibration_data, importer, loaded
        gc.collect()
        # Inside the build directory: the MPK manifest records the checksum of the ONNX it compiled from.
        try:
            quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())
        except SystemExit as error:
            raise RuntimeError(f"Model Compiler failed to compile {MODEL_ID} {profile_id}") from error

        compiled = find_one_mpk(build_dir / "mpk")
        # Audit before copying, so a rejected MPK never leaves the temporary build.
        audit_mpk(compiled)
        component_dir = output_dir / COMPONENT_ID
        component_dir.mkdir()
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    (source,) = arguments.models
    archive = compile_model(
        source, arguments.output_dir, arguments.build_profile, arguments.dataset, arguments.fidelity_dataset
    )
    print(f"Compiled MPK: {archive}", flush=True)
    return 0


def _require_bf16_readout(quantized: Any) -> None:
    """Fail when the Model Compiler ignored the read-out's BF16 marks, which would silently build plain W8A8."""
    # The quantized model keeps its network private, and the compiler renames every node, so count by operation.
    counts = Counter(
        type(node.ir.operation).__name__
        for node in quantized._net.iter_nodes_recursive()
        if getattr(node.ir, "quant_config", None) is not None
        and node.ir.quant_config.quantization_precision.value == QuantizationPrecision.BFLOAT_16
    )
    LOG.info("BF16 operations: %s", dict(sorted(counts.items())))
    if counts["SoftmaxOp"] != 2:
        raise RuntimeError(f"expected both read-out softmaxes in BF16, found {dict(counts)}")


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


def measure_fidelity(
    source: Path, candidate: Any, dataset: Path, config: dict[str, Any], profile_id: str
) -> dict[str, Any]:
    """Compare the quantized graph's disparity with the ONNX source on the declared Scene Flow pairs."""
    selection = config["selection"]
    selected = selected_pairs(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    frames, truths = read_pairs(dataset, selected)
    reference = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    compared = []
    scores: dict[str, list[float]] = {"ONNX": [], "quantized": []}
    for index, (left, _, _) in enumerate(selected):
        frame = frames[index : index + 1]
        expected = reference.run([OUTPUT], {INPUT: frame.transpose(0, 3, 1, 2)})[0].astype(np.float64)
        outputs = candidate.execute(inputs={InputName(INPUT): frame}, use_jax=True)
        actual = np.asarray(outputs[0], dtype=np.float64).reshape(expected.shape)
        compared.append({OUTPUT: (expected, actual)})
        scores["ONNX"].append(end_point_error(expected, truths[index]))
        scores["quantized"].append(end_point_error(actual, truths[index]))
        LOG.info(
            "Fidelity %s: %.4f px from the ONNX; Scene Flow EPE %.3f px ONNX, %.3f px quantized",
            left,
            float(np.mean(np.abs(actual - expected))),
            scores["ONNX"][-1],
            scores["quantized"][-1],
        )
    onnx_epe, quantized_epe = float(np.mean(scores["ONNX"])), float(np.mean(scores["quantized"]))
    LOG.info(
        "Scene Flow EPE on the %d fidelity pairs: %.3f px ONNX, %.3f px quantized (%+.1f%%)",
        len(selected),
        onnx_epe,
        quantized_epe,
        100 * (quantized_epe / onnx_epe - 1),
    )
    return fidelity_report(
        MODEL_ID,
        profile_id,
        config,
        compared,
        reference="ONNX source (ONNX Runtime)",
        candidate="Quantized AFE graph (JAX execute)",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    raise SystemExit(main())
