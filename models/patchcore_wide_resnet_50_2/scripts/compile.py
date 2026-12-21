#!/usr/bin/env python3
"""Compile PatchCore Wide ResNet-50-2's converted patch feature extractor into a Modalix MPK and measure its numerical
fidelity.

See docs/getting-started.md for compile setup and commands.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import fidelity_samples, prepare_calibration_data
from model_utils.compile import (
    audit_float32_single_mla_mpk,
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from model_utils.fidelity import write_fidelity_report
from model_utils.onnx_graph import open_session
from quantize import quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import FEATURES, GRID, INPUT, INTERFACE, OUTPUTS

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = MODEL_DIR.name
COMPONENT_ID = "model"
# What numerical fidelity compares the quantized graph with.
REFERENCE = "Converted ONNX, Wide ResNet-50-2 layer2 and layer3 patch features (ONNX Runtime)"


def compile_model(
    source: Path, output_dir: Path, profile_id: str, dataset: Path | None, fidelity_dataset: Path
) -> Path:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    # Resolved first, so an unsupported precision stops before any output exists.
    config = quantization_config(parameters)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")

        sample_count = int(parameters["calibration_samples"])
        logging.info("Calibrating %s with %d sample(s)", profile_id, sample_count)
        samples = prepare_calibration_data(dataset, sample_count)
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples}))

    importer = onnx_source(str(source), shape_dict={INPUT: tuple(INTERFACE[INPUT])}, layout="NCHW")
    loaded = load_model(importer, target=gen2_target)
    try:
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=config,
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
    except SystemExit as error:
        # AFE reports a failed quantization by raising SystemExit, which would exit with status 0.
        raise RuntimeError(f"Model Compiler failed to quantize {MODEL_ID} {profile_id}") from error

    # Before the MLA compile, so a broken quantization shows early.
    output_dir.mkdir(parents=True, exist_ok=False)
    compared = compare_patch_features(source, quantized, fidelity_samples(fidelity_dataset))
    write_fidelity_report(MODEL_DIR, profile_id, compared, output_dir, reference=REFERENCE)

    with temporary_build_dir() as build_dir:
        try:
            quantized.compile(output_path=str(build_dir), log_level=compiler_log_level())
        except SystemExit as error:
            raise RuntimeError(f"Model Compiler failed to compile {MODEL_ID}") from error

        # Only an audited archive reaches the component directory. The MPK returns the grid channels last. INT8
        # activations end in a dequantize and BF16 activations in a cast, so every build returns float32 features.
        compiled = find_one_mpk(build_dir)
        output_kernel = "dequantization_transform" if parameters["precision"] == "w8a8" else "cast_transform"
        audit_float32_single_mla_mpk(
            compiled, {INPUT: INTERFACE[INPUT]}, [(1, GRID, GRID, FEATURES)], output_kernel=output_kernel
        )
        component_dir = output_dir / COMPONENT_ID
        component_dir.mkdir()
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive


def compare_patch_features(source: Path, quantized: Any, samples: np.ndarray) -> list[dict[str, Any]]:
    """Each sample's patch features from the ONNX source in ONNX Runtime and from the quantized graph, both NCHW.

    model_utils.fidelity.compare_with_onnx pairs an output whose shape differs from the ONNX's by size alone, and
    would reshape the quantized 1x28x28x1536 grid to 1x1536x28x28, which scrambles it, so this recipe pairs its own.
    """
    session = open_session(source)
    (name,) = OUTPUTS
    compared = []
    for sample in samples:
        (expected,) = session.run(None, {INPUT: sample.transpose(2, 0, 1)[None]})
        (actual,) = quantized.execute(inputs={InputName(INPUT): sample[None]}, use_jax=True)
        # Copied, because the compiler may reuse an output's storage on the next execute.
        actual = np.array(actual)
        if actual.shape == (1, GRID, GRID, FEATURES):
            actual = actual.transpose(0, 3, 1, 2)
        if list(actual.shape) != INTERFACE[name]:
            raise RuntimeError(f"unexpected {name} shape {actual.shape}, expected {INTERFACE[name]}")
        compared.append({name: (expected, actual)})
    return compared


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    (model,) = arguments.models
    archive = compile_model(
        model, arguments.output_dir, arguments.build_profile, arguments.dataset, arguments.fidelity_dataset
    )
    print(f"Compiled MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
