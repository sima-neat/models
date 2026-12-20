#!/usr/bin/env python3
r"""Compile the converted DETR ResNet-50 ONNX, which convert.py rewrote for the MLA, into one Modalix MPK.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the ONNX the conversion wrote (step 4). $calibration is the coco-2017-cal archive that step
3 fetches, or a directory with at least 20 .jpg, .jpeg or .webp images in a cal2017/ folder.

    python models/detr_resnet_50/scripts/compile.py \
        --model build/detr_resnet_50/onnx/model.onnx \
        --build-profile w8a8_mixed \
        --dataset "$calibration" \
        --output-dir build/detr_resnet_50/w8a8_mixed

w8a8_mixed calibrates on 20 seeded cal2017 images, marks its BF16 regions on a copy of the graph, and stops unless the
attention quantized BF16. It writes

    build/detr_resnet_50/w8a8_mixed/model/detr_resnet_50_w8a8_mixed_mpk.tar.gz

inference.py reads the model folder as the package, and the benchmarks take the MPK as --mpk. w16a16 reads no
calibration images: leave out --dataset and use a fresh output directory.
"""

from __future__ import annotations

import logging
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import onnx
from afe.apis.defines import gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.load.importers.general_importer import onnx_source
from calibration import prepare_calibration_data
from model_utils.compile import (
    audit_single_mla_mpk,
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from quantize import apply_mixed_precision, bf16_regions, quantization_config
from surgery import INPUT, INPUT_SHAPE, OUTPUT_SHAPES, OUTPUTS

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "detr_resnet_50"
COMPONENT_ID = "model"
# MPK manifests record each public tensor's size in bytes; the MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [math.prod(OUTPUT_SHAPES[name]) * 4 for name in OUTPUTS]
# What AFE lowers the attention blocks' BF16 operations to: one softmax per block, and a slice-concat for each of the
# 50 Q, K and V head splits and 17 head merges. The input projection's flatten into tokens is one more, which stays
# INT8 with the backbone.
ATTENTION_BF16_OPERATIONS = {"SoftmaxOp": 17, "SliceConcatOp": 67}


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> Path:
    """Quantize and compile the converted graph for one build profile and return its audited MPK."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    quantization = quantization_config(parameters)
    regions = bf16_regions(profile_id, parameters)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")

        sample_count = int(parameters["calibration_samples"])
        logging.info("Calibrating %s with %d sample(s)", parameters["precision"], sample_count)
        calibration_data = prepare_calibration_data(dataset, sample_count, INPUT)

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build_dir:
        graph = source
        if regions:
            # A mixed build profile marks a copy, so the converted graph stays as published for the next profile.
            graph = build_dir / "model.onnx"
            onnx.save(apply_mixed_precision(onnx.load(source), profile_id), graph)

        importer = onnx_source(
            str(graph), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NCHW", flexible_batch_size=True
        )
        loaded = load_model(importer, target=gen2_target)
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization,
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )

        operations, bf16 = _operation_counts(quantized)
        logging.info("Quantized operations: %s", dict(sorted(operations.items())))
        if regions:
            _require_bf16_regions(bf16, regions)

        quantized.compile(
            output_path=str(build_dir / "mpk"),
            log_level=compiler_log_level(),
            # The option applies to every layer norm and INT8 ones reject it, so a build keeps FP32 intermediates
            # only when all its layer norms run BF16.
            layer_norm_use_fp32_intermediates=bf16["LayerNormOp"] == operations["LayerNormOp"] > 0,
        )

        compiled = find_one_mpk(build_dir / "mpk")
        audit_mpk(compiled)
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # force replaces any handler an import installed first, which would otherwise drop these lines from the job log.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    (model,) = arguments.models
    archive = compile_model(model, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)

    return 0


def _operation_counts(quantized: Any) -> tuple[Counter[str], Counter[str]]:
    """Count the quantized operations by type: all of them, and those that run BF16."""
    # The quantized model keeps its network private, and AFE renames every node, so count by operation.
    operations, bf16 = Counter(), Counter()
    for node in quantized._net.iter_nodes_recursive():
        config = getattr(node.ir, "quant_config", None)
        if config is None:
            continue

        kind = type(node.ir.operation).__name__
        operations[kind] += 1
        if config.quantization_precision.value == QuantizationPrecision.BFLOAT_16:
            bf16[kind] += 1

    return operations, bf16


def _require_bf16_regions(bf16: Counter[str], regions: list[str]) -> None:
    """Fail when AFE ignored a BF16 annotation, which would silently requantize the attention to INT8."""
    logging.info("BF16 operations: %s", dict(sorted(bf16.items())))
    expected = {kind: count if "attention" in regions else 0 for kind, count in ATTENTION_BF16_OPERATIONS.items()}
    found = {kind: bf16[kind] for kind in ATTENTION_BF16_OPERATIONS}
    if not bf16 or found != expected:
        raise RuntimeError(f"expected BF16 attention operations {expected}, found {found}")


def audit_mpk(archive: Path) -> None:
    """Require the whole network on one MLA segment, with no host code, and the converted graph's float32 interface.

    Every build profile ends in pass_through: the MPK returns the graph's float32 outputs unchanged.
    """
    audit_single_mla_mpk(archive, input_bytes=INPUT_BYTES, output_bytes=OUTPUT_BYTES, output_kernel="pass_through")


if __name__ == "__main__":
    raise SystemExit(main())
