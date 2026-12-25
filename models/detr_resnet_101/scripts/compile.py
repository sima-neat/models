#!/usr/bin/env python3
"""Compile the converted DETR ResNet-101 ONNX into one Modalix MPK.

See docs/getting-started.md for environment setup and compile commands.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import prepare_calibration_data
from model_utils.compile import (
    audit_float32_single_mla_mpk,
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from quantize import (
    apply_mixed_precision,
    bf16_regions,
    operation_counts,
    quantization_config,
    require_mixed_precision,
)
from sima_utils.data.data_generator import DataGenerator
from surgery import INPUT, INPUT_SHAPE, OUTPUT_SHAPES, OUTPUTS

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "detr_resnet_101"
COMPONENT_ID = "model"


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> Path:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    quantization = quantization_config(parameters)
    regions = bf16_regions(profile_id, parameters)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")

        sample_count = int(parameters["calibration_samples"])
        logging.info("Calibrating %s with %d sample(s)", parameters["precision"], sample_count)
        images = prepare_calibration_data(dataset, sample_count)
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): images}))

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

        operations, bf16 = operation_counts(quantized)
        logging.info("Quantized operations: %s", dict(sorted(operations.items())))
        if regions:
            require_mixed_precision(bf16, regions)

        quantized.compile(
            output_path=str(build_dir / "mpk"),
            log_level=compiler_log_level(),
            # The option applies to every layer norm and INT8 ones reject it, so a build keeps FP32 intermediates
            # only when all its layer norms run BF16.
            layer_norm_use_fp32_intermediates=bf16["LayerNormOp"] == operations["LayerNormOp"] > 0,
        )

        compiled = find_one_mpk(build_dir / "mpk")
        audit_float32_single_mla_mpk(compiled, {INPUT: INPUT_SHAPE}, [OUTPUT_SHAPES[name] for name in OUTPUTS])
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


if __name__ == "__main__":
    raise SystemExit(main())
