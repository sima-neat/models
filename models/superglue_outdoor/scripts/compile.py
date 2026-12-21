#!/usr/bin/env python3
r"""Compile SuperGlue outdoor's converted matcher ONNX into one Modalix MPK.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the ONNX the conversion wrote (step 4). $calibration is the yfcc100m-keypoints-cal archive
that step 3 fetches, or its extracted directory with annotations/images.txt, annotations/pairs_cal.txt and the cal/
features, holding at least 20 pairs whose images both have 512 keypoints.

    python models/superglue_outdoor/scripts/compile.py \
        --model build/superglue_outdoor/onnx/model.onnx \
        --build-profile w8a8_mixed \
        --dataset "$calibration" \
        --output-dir build/superglue_outdoor/w8a8_mixed

w8a8_mixed calibrates on the first 20 pairs of a seeded shuffle, marks its BF16 regions on a copy of the graph, and
stops unless its 36 attention softmaxes quantized BF16. Every build stops before the MLA compile unless its best matches
on one synthetic pair, not drawn from the dataset, agree with FP32's. It writes

    build/superglue_outdoor/w8a8_mixed/model/superglue_outdoor_w8a8_mixed_mpk.tar.gz

inference.py reads the model folder as the package, and the benchmarks take the MPK as --mpk. w16a16 reads no
calibration pairs: leave out --dataset and use a fresh output directory.
"""

from __future__ import annotations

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
from calibration import prepare_calibration_data
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from quantize import apply_mixed_precision, quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import INPUTS, KEYPOINTS
from utils.compile_helpers import annotated_precisions, audit_mpk, onnx_reference_couplings, synthetic_pair

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "superglue_outdoor"
COMPONENT_ID = "model"
# Share of re-observed keypoints whose quantized best match must equal FP32's. W8A8 with its BF16 regions keeps
# 0.926, while plain W8A8 keeps 0.641 and does not pass.
MIN_MATCH_AGREEMENT = {"w16a16": 0.95, "w8a16": 0.95, "w8a8": 0.85}
# Softmaxes in the matcher: one per attention, in 18 layers on two images.
SOFTMAXES = 36


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> Path:
    """Quantize the matcher for one build profile, check its matches against FP32, then compile and audit its MPK."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    precision = parameters["precision"]
    # Checks the profile's bf16_regions before it returns the source unmarked.
    source_graph = onnx.load(source)
    marked = apply_mixed_precision(source_graph, profile_id)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"a {precision} build calibrates; pass --dataset")
        sample_count = int(parameters["calibration_samples"])
        print(f"Calibrating on {sample_count} yfcc100m-keypoints cal pairs", flush=True)
        samples = prepare_calibration_data(dataset, sample_count)
        calibration_data = convert_data_generator_to_iterable(
            DataGenerator({InputName(name): samples[name] for name in samples})
        )

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build_dir:
        graph = source
        if marked is not source_graph:
            # The marks go on a copy, so the check against FP32 still runs the unmarked source.
            graph = build_dir / "annotated.onnx"
            onnx.save(marked, graph)
            marks = annotated_precisions(marked)
            print(
                f"Marked {marks['bfloat16']} operations BF16 and {marks['int8']} INT8 for {parameters['bf16_regions']}",
                flush=True,
            )
        importer = onnx_source(
            str(graph),
            shape_dict={name: tuple(shape) for name, shape in INPUTS.items()},
            layout="NCHW",
            flexible_batch_size=True,
        )
        loaded = load_model(importer, target=gen2_target)
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization_config(parameters),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
        if marked is not source_graph:
            require_mixed_precision(quantized, parameters["bf16_regions"])
        agreement = check_quantized_matches(source, quantized, MIN_MATCH_AGREEMENT[precision])
        # The Model Compiler configures logging before this script runs, so the script prints its own lines.
        print(f"Quantized best matches agree with FP32 for {agreement:.3f} of re-observed keypoints", flush=True)
        quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())

        compiled = find_one_mpk(build_dir / "mpk")
        audit_mpk(compiled)
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive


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
    softmaxes = SOFTMAXES if "attention" in regions else 0
    if not counts or counts["SoftmaxOp"] != softmaxes:
        raise RuntimeError(f"expected BF16 operations including {softmaxes} softmaxes, found {dict(counts)}")


def check_quantized_matches(source: Path, quantized: Any, minimum: float = MIN_MATCH_AGREEMENT["w16a16"]) -> float:
    """Require the quantized matcher's couplings to be finite and to keep FP32's best match for re-observed keypoints.

    Runs the quantized model through the Model Compiler's own execution and the source ONNX through ONNX Runtime
    on the synthetic pair; returns the share of re-observed image-0 keypoints whose best image-1 keypoint
    agrees.
    """
    pair = synthetic_pair()
    expected = onnx_reference_couplings(source, pair.inputs)
    # The compiler's execution returns channels-last [1, 1, i, j].
    output = np.asarray(quantized.execute(pair.inputs, fast_mode=False)[0], dtype=np.float32)
    actual = output.reshape(KEYPOINTS + 1, KEYPOINTS + 1)[:KEYPOINTS, :KEYPOINTS]
    if not np.isfinite(output).all():
        raise RuntimeError(f"quantized couplings hold {int((~np.isfinite(output)).sum())} non-finite values")
    agreement = float((actual[pair.shared].argmax(1) == expected[pair.shared].argmax(1)).mean())
    if agreement < minimum:
        raise RuntimeError(f"quantized best matches agree with FP32 for only {agreement:.3f} of re-observed keypoints")
    return agreement


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    (model,) = arguments.models
    archive = compile_model(model, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
