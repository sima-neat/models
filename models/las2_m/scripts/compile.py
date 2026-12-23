#!/usr/bin/env python3
"""Compile the converted LAS2-M ONNX into one Modalix MPK and measure its disparity fidelity.

See docs/getting-started.md for setup and commands.
"""

# Copied from models/lightstereo_s/scripts/compile.py

from __future__ import annotations

import gc
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import prepare_calibration_data, read_pairs, selected_pairs
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from quantize import apply_mixed_precision, log_precisions, quantization_config, require_mixed_precision
from scene_flow import INPUT
from sima_utils.data.data_generator import DataGenerator
from surgery import INTERFACE
from utils.compile_helpers import audit_mpk, build_fidelity_report, onnx_reference, save_fidelity_report

# Importing afe leaves the root logger at WARNING, so the recipe logs through its own INFO logger.
LOG = logging.getLogger("las2_m.compile")
LOG.setLevel(logging.INFO)
MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "las2_m"
COMPONENT_ID = "model"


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

    # Returns the source itself when the build marks nothing.
    converted = onnx.load(source)
    marked = apply_mixed_precision(converted, profile_id)
    mixed = marked is not converted

    with temporary_build_dir() as build_dir:
        graph = source
        if mixed:
            # Fidelity runs the unmarked published graph in ONNX Runtime, so the marks go on a copy.
            graph = build_dir / "model-bf16-regions.onnx"
            onnx.save(marked, graph)
            LOG.info("Marked the BF16 regions %s", parameters["bf16_regions"])
        del marked

        count = int(parameters["calibration_samples"])
        frames = prepare_calibration_data(dataset, count, seed)
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): frames}))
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
        log_precisions(quantized)
        if mixed:
            require_mixed_precision(quantized, converted)

        LOG.info("Measuring numerical fidelity on %d pairs", fidelity["selection"]["samples"])
        report = measure_fidelity(source, quantized, fidelity_dataset, fidelity, profile_id)
        LOG.info("Fidelity: %s", report["metrics"][0])
        save_fidelity_report(output_dir, report)

        # The calibration frames and the float graphs are released. Collecting them lowers the compile's peak memory.
        del converted, frames, calibration_data, importer, loaded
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


def measure_fidelity(
    source: Path, candidate: Any, dataset: Path, config: dict[str, Any], profile_id: str
) -> dict[str, Any]:
    """Compare the quantized graph's disparity with the ONNX source on the declared Scene Flow pairs."""
    selection = config["selection"]
    selected = selected_pairs(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    frames, truths = read_pairs(dataset, selected)
    expected = onnx_reference(source, frames)
    actual = []
    for index, reference in enumerate(expected):
        outputs = candidate.execute(inputs={InputName(INPUT): frames[index : index + 1]}, use_jax=True)
        actual.append(np.asarray(outputs[0], dtype=np.float64).reshape(reference.shape))
    return build_fidelity_report(MODEL_ID, profile_id, config, selected, truths, expected, actual, LOG)


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    (source,) = arguments.models
    archive = compile_model(
        source, arguments.output_dir, arguments.build_profile, arguments.dataset, arguments.fidelity_dataset
    )
    print(f"Compiled MPK: {archive}", flush=True)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    raise SystemExit(main())
