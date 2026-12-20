#!/usr/bin/env python3
r"""Compile the converted SegFormer-B0 ONNX into one Modalix MPK and measure its numerical fidelity.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the ONNX the conversion wrote (step 4). $calibration is the coco-2017-cal archive that step
3 fetches, or a directory with at least 20 .jpg, .jpeg or .webp images in a cal2017/ folder. $validation is the
coco-2017-val archive that step 3 fetches, or a directory with at least 5 such images in a val2017/ folder. Calibration
draws 20 seeded cal2017 images, and fidelity compares images 0 to 4 of a seeded shuffle of val2017.

    python models/segformer_b0_ade_512/scripts/compile.py \
        --model build/segformer_b0_ade_512/onnx/model.onnx \
        --build-profile w8a8_mixed \
        --dataset "$calibration" \
        --fidelity-dataset "$validation" \
        --output-dir build/segformer_b0_ade_512/w8a8_mixed

w8a8_mixed marks its BF16 regions on a copy of the graph and stops unless they quantized BF16. It writes

    build/segformer_b0_ade_512/w8a8_mixed/model/segformer_b0_ade_512_w8a8_mixed_mpk.tar.gz
    build/segformer_b0_ade_512/w8a8_mixed/fidelity.json

inference.py reads the model folder as the package, and the benchmarks take the MPK as --mpk. w8a8 calibrates the same
way without marks. w16a16 reads no calibration images: leave out --dataset, keep --fidelity-dataset and use a fresh
output directory.
"""

from __future__ import annotations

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
from calibration import IMAGE_SIZE, INPUT, fidelity_names, prepare_calibration_data, preprocess_image
from model_inputs.images import read_images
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
from onnx import helper
from quantize import apply_mixed_precision, quantization_config

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "segformer_b0_ade_512"
COMPONENT_ID = "model"
INPUT_SHAPE = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
CLASS_COUNT = 150
LOGITS_SHAPE = (1, CLASS_COUNT, IMAGE_SIZE // 4, IMAGE_SIZE // 4)
# MPK manifests record each public tensor's size in bytes; the MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [math.prod(LOGITS_SHAPE) * 4]
# In the mixed build, four patch-embedding LayerNorms normalize INT8 inputs; the other 20 normalize BF16 inputs.
# AFE lowers all 24 marked LayerNorms' scale and shift as BF16 convolutions.
# Unfused GELUs are identified by their Erf operation.
REGION_BF16_OPERATIONS = {
    "attention_core": {("SoftmaxOp",): 8},
    "norms": {("LayerNormOp",): 20, ("ConvAddActivationOp",): 24},
    "gelu": {("GeluOp", "ErfOp"): 8},
}


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> tuple[Path, Any]:
    """Quantize and compile the converted graph for one build profile; return its audited MPK and quantized model."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    # Checks the profile's bf16_regions before it returns the source unmarked.
    marked = apply_mixed_precision(onnx.load(source), profile_id)
    marks = annotated_precisions(marked)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")

        calibration_data = prepare_calibration_data(dataset, int(parameters["calibration_samples"]), INPUT)

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build_dir:
        graph = source
        if marks:
            # The marks go on a copy, so the fidelity check still compares with the unmarked source.
            graph = build_dir / "model.onnx"
            onnx.save(marked, graph)
            logging.info("Precision marks for %s: %s", parameters["bf16_regions"], dict(Counter(marks.values())))

        importer = onnx_source(str(graph), shape_dict={INPUT: INPUT_SHAPE}, layout="NCHW")
        loaded = load_model(importer, target=gen2_target)

        logging.info("Quantizing %s", parameters["precision"])
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization_config(parameters),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
        if marks:
            _check_precision(quantized, marks, parameters["bf16_regions"])

        quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())

        compiled = find_one_mpk(build_dir / "mpk")
        audit_mpk(compiled)
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive, quantized


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # force replaces any handler an import installed first, which would otherwise drop these lines from the job log.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    fidelity = load_metadata(MODEL_DIR)["numerical_fidelity"]
    (model,) = arguments.models
    archive, quantized = compile_model(model, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)

    logging.info("Measuring numerical fidelity on %d images", fidelity["selection"]["samples"])
    report = measure_fidelity(model, quantized, arguments.fidelity_dataset, fidelity, arguments.build_profile)
    (arguments.output_dir / "fidelity.json").write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    logging.info("Fidelity: %s", report["metrics"][0])

    return 0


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


def _check_precision(quantized: Any, marks: dict[str, str], regions: list[str]) -> None:
    """Verify source precision marks and the BF16 operation counts after AFE lowering."""
    bf16, mismatches = Counter(), []
    for node in quantized._net.iter_nodes_recursive():
        config = getattr(node.ir, "quant_config", None)
        if config is None or config.quantization_precision.value is None:
            continue

        precision = config.quantization_precision.value
        kind = type(node.ir.operation).__name__
        if precision == QuantizationPrecision.BFLOAT_16:
            bf16[kind] += 1

        # LayerNorm's mark applies to its affine convolution; its normalization is checked by count.
        if kind == "LayerNormOp":
            continue

        marked = {QuantizationPrecision(marks[name]) for name in node.source_node_names or () if name in marks}
        if marked and marked != {precision}:
            mismatches.append(
                f"{node.name} ({kind}): {getattr(precision, 'value', '-')}, "
                f"expected {sorted(item.value for item in marked)} from {node.source_node_names}"
            )

    if mismatches:
        raise RuntimeError("Operations did not quantize at their marked precision:\n" + "\n".join(mismatches))

    _require_bf16_regions(bf16, regions)


def _require_bf16_regions(bf16: Counter[str], regions: list[str]) -> None:
    """Fail when AFE ignored a BF16 mark, which would silently requantize the region to INT8."""
    logging.info("BF16 operations: %s", dict(sorted(bf16.items())))
    expected, found = {}, {}
    for region, counts in REGION_BF16_OPERATIONS.items():
        for kinds, count in counts.items():
            key = f"{region}:{'|'.join(kinds)}"
            expected[key] = count if region in regions else 0
            found[key] = sum(bf16[kind] for kind in kinds)

    if found != expected:
        raise RuntimeError(f"expected BF16 operations by region {expected}, found {found}")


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


def _logits(outputs: Any) -> np.ndarray:
    """The quantized graph's logits in the ONNX NCHW order; the SDK returns them channels-last."""
    logits = np.asarray(outputs[0], dtype=np.float64)
    if logits.shape == (1, *LOGITS_SHAPE[2:], CLASS_COUNT):
        logits = logits.transpose(0, 3, 1, 2)

    if logits.shape != LOGITS_SHAPE:
        raise RuntimeError(f"unexpected logits shape {logits.shape}")

    return logits


def measure_fidelity(source: Path, candidate: Any, dataset: Path, config: dict[str, Any], profile_id: str) -> dict:
    """Compare the quantized graph's logits and per-pixel classes with the ONNX source on val2017 images."""
    selection = config["selection"]
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)

    reference = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    compared = []
    agreeing = pixels = 0

    for name in names:
        sample = preprocess_image(images[name])
        expected = reference.run(None, {INPUT: sample.transpose(2, 0, 1)[None]})[0]
        actual = _logits(candidate.execute(inputs={InputName(INPUT): sample[None]}, use_jax=True))
        compared.append({"logits": (expected, actual)})
        agreeing += int(np.sum(actual.argmax(1) == expected.argmax(1)))
        pixels += expected.shape[2] * expected.shape[3]

    # The fidelity schema holds only the numerical metrics, so the class agreement goes to the log.
    logging.info("Per-pixel class agreement with the ONNX source: %.4f over %d images", agreeing / pixels, len(names))

    return fidelity_report(
        MODEL_ID,
        profile_id,
        config,
        compared,
        reference="ONNX source (ONNX Runtime)",
        candidate="Quantized AFE graph (JAX execute)",
    )


if __name__ == "__main__":
    raise SystemExit(main())
