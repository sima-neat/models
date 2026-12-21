#!/usr/bin/env python3
r"""Compile LightGlue's converted matcher ONNX into a Modalix MPK and measure its numerical fidelity.

The converted ONNX is static: two images' 512 keypoint encodings and descriptors in, their soft assignment out. Run it
from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the ONNX the conversion wrote (step 4). $calibration is the yfcc100m-keypoints-cal archive
that step 3 fetches, or its extracted directory with annotations/images.txt, annotations/pairs_cal.txt and the cal/
features. It is both datasets, and needs at least 37 pairs whose images both have 512 keypoints: the build shuffles
those pairs with seed 42, calibrates on pairs 0 to 19, and compares the quantized graph's assignment with the ONNX's on
pairs 32 to 36.

    python models/lightglue_superpoint/scripts/compile.py \
        --model build/lightglue_superpoint/onnx/model.onnx \
        --build-profile w8a8_mixed \
        --dataset "$calibration" \
        --fidelity-dataset "$calibration" \
        --output-dir build/lightglue_superpoint/w8a8_mixed

w8a8_mixed marks its BF16 regions on a copy of the graph and stops unless its 36 attention softmaxes quantized BF16.
Every build stops before the MLA compile when its matches overlap the ONNX's too little. It writes

    build/lightglue_superpoint/w8a8_mixed/model/lightglue_superpoint_w8a8_mixed_mpk.tar.gz
    build/lightglue_superpoint/w8a8_mixed/fidelity.json

inference.py reads the model folder as the package, and the benchmarks take the MPK as --mpk. w8a8 calibrates the same
way without marks. w16a16 reads no calibration pairs: leave out --dataset, keep --fidelity-dataset and use a fresh
output directory.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import KEYPOINTS, fidelity_samples, prepare_calibration_data
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from model_utils.fidelity import fidelity_report
from quantize import apply_mixed_precision, quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import INPUTS
from utils.compile_helpers import annotated_precisions, audit_mpk, match_overlap, onnx_reference_assignments

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "lightglue_superpoint"
COMPONENT_ID = "model"
OUTPUT_NAME = "assignment"
# The least overlap of a build's matches with the ONNX's. The assignment's own cosine overstates the change: its entries
# sit near 0 or 1, and a keypoint whose two best partners are close can swap them under BF16 rounding. BF16 activations
# keep most matches and INT8 ones may lose more but must not collapse. A broken operator or a collapsed build shows up
# as a low overlap. The floors are per precision.
MATCH_OVERLAP_FLOORS = {"w16a16": 0.9, "w8a16": 0.9, "w8a8": 0.6}
# Softmaxes in the attention region: one per attention, in nine layers of self and cross attention on two images.
ATTENTION_SOFTMAXES = 36


def compile_model(
    source: Path, output_dir: Path, profile_id: str, dataset: Path | None, fidelity_dataset: Path
) -> dict[str, Any]:
    """Quantize the matcher for one build profile, stop it if its matches drift from the ONNX's, then compile and
    audit its MPK in output_dir/model. Returns the numerical fidelity report."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    precision = parameters["precision"]
    fidelity = _metadata()["numerical_fidelity"]
    # Checks the profile's bf16_regions before it returns the source unmarked.
    source_graph = onnx.load(source)
    marked = apply_mixed_precision(source_graph, profile_id)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} calibrates; pass --dataset")
        sample_count = int(parameters["calibration_samples"])
        print(f"Calibrating on {sample_count} yfcc100m-keypoints cal pairs", flush=True)
        # Calibration takes the first pairs of the order whose later span numerical fidelity measures.
        samples = prepare_calibration_data(dataset, sample_count, int(fidelity["selection"]["seed"]))
        calibration_data = convert_data_generator_to_iterable(
            DataGenerator({InputName(name): samples[name] for name in samples})
        )

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build_dir:
        graph = source
        if marked is not source_graph:
            # The marks go on a copy, so numerical fidelity still compares with the unmarked source.
            graph = build_dir / "annotated.onnx"
            onnx.save(marked, graph)
            marks = annotated_precisions(marked)
            print(
                f"Marked {marks['bfloat16']} operations BF16 and {marks['int8']} INT8 for {parameters['bf16_regions']}",
                flush=True,
            )
        shapes = {name: tuple(shape) for name, shape in INPUTS.items()}
        importer = onnx_source(str(graph), shape_dict=shapes, layout="NCHW", flexible_batch_size=True)
        loaded = load_model(importer, target=gen2_target)
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization_config(parameters),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
        if marked is not source_graph:
            require_mixed_precision(quantized, parameters["bf16_regions"])

        # Before the MLA compile, so a broken quantization stops the build early. Printed, not logged: the Model
        # Compiler's logging setup drops this script's INFO records.
        print(f"Measuring numerical fidelity on {fidelity['selection']['samples']} pairs", flush=True)
        report, overlap = measure_fidelity(source, quantized, fidelity_dataset, fidelity, profile_id)
        for metric in report["metrics"]:
            print(
                f"Fidelity {metric['name']}: cosine {metric['cosine_similarity']:.4f}, "
                f"max |error| {metric['max_absolute_error']:.4f}",
                flush=True,
            )
        print(f"Fidelity matches: overlap {overlap:.4f} with the ONNX's", flush=True)
        require_match_overlap(precision, overlap)

        quantized.compile(
            output_path=str(build_dir / "mpk"),
            log_level=compiler_log_level(),
            # The option applies to every layer norm, and INT8 ones reject it.
            layer_norm_use_fp32_intermediates=_bf16_activations(precision),
        )

        compiled = find_one_mpk(build_dir / "mpk")
        audit_mpk(compiled)
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)
        print(f"Compiled MPK: {archive}", flush=True)

    return report


def _metadata() -> dict[str, Any]:
    return load_metadata(MODEL_DIR)


def _bf16_activations(precision: str) -> bool:
    """w16a16 and w8a16 keep activations in BF16, which need no calibrated ranges; w8a8's INT8 activations do."""
    return precision in ("w16a16", "w8a16")


def require_mixed_precision(quantized: Any, regions: list[str]) -> None:
    """Fail when the compiler ignored the BF16 annotations, which would silently build plain W8A8."""
    # The quantized model keeps its network private, and the compiler renames every node, so count by operation.
    counts = Counter(
        type(node.ir.operation).__name__
        for node in quantized._net.iter_nodes_recursive()
        if getattr(node.ir, "quant_config", None) is not None
        and node.ir.quant_config.quantization_precision.value == QuantizationPrecision.BFLOAT_16
    )
    print(f"BF16 operations: {dict(sorted(counts.items()))}", flush=True)
    softmaxes = ATTENTION_SOFTMAXES if "attention" in regions else 0
    if not counts or counts["SoftmaxOp"] != softmaxes:
        raise RuntimeError(f"expected BF16 operations including {softmaxes} softmaxes, found {dict(counts)}")


def require_match_overlap(precision: str, overlap: float) -> None:
    """Stop a build whose matches overlap the ONNX's no more than its precision's floor."""
    floor = MATCH_OVERLAP_FLOORS[precision]
    if not overlap > floor:
        raise RuntimeError(f"{precision}'s matches overlap the ONNX's by {overlap:.4f}, not above the {floor} floor")


def measure_fidelity(
    source: Path, quantized: Any, dataset: Path, fidelity: dict[str, Any], profile_id: str
) -> tuple[dict[str, Any], float]:
    """Compare the quantized graph with the ONNX source on the declared cal pairs: the fidelity report of the
    assignment, and the overlap of the matches LightGlue extracts from the two assignments."""
    selection = fidelity["selection"]
    samples = fidelity_samples(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    expected_assignments = onnx_reference_assignments(source, OUTPUT_NAME, samples)

    assignments = []
    for inputs, expected in zip(samples, expected_assignments, strict=True):
        outputs = quantized.execute(inputs={InputName(name): value for name, value in inputs.items()}, use_jax=True)
        (actual,) = [np.asarray(output) for output in outputs]
        # The compiler returns the assignment channels-last, [1, 1, i, j].
        if actual.shape != (1, 1, KEYPOINTS, KEYPOINTS):
            raise RuntimeError(
                f"the quantized graph returns its assignment as {actual.shape}, expected {(1, 1, KEYPOINTS, KEYPOINTS)}"
            )
        assignments.append((expected, actual.reshape(KEYPOINTS, KEYPOINTS)))

    report = fidelity_report(
        MODEL_ID,
        profile_id,
        fidelity,
        [{OUTPUT_NAME: assignment} for assignment in assignments],
        reference="ONNX source (ONNX Runtime)",
        candidate="Quantized AFE graph (JAX execute)",
    )
    return report, match_overlap(assignments)


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    (model,) = arguments.models
    report = compile_model(
        model, arguments.output_dir, arguments.build_profile, arguments.dataset, arguments.fidelity_dataset
    )
    (arguments.output_dir / "fidelity.json").write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
