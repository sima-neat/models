#!/usr/bin/env python3
"""Compile the converted RetinaFace MobileNet 0.25 ONNX into one Modalix MPK and measure its numerical fidelity.

See docs/getting-started.md for the Model Compiler environment and compile command.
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
from surgery import INPUT, INPUT_SHAPE, OUTPUT_SHAPES, OUTPUTS
from utils.compile_helpers import pair_outputs

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "retinaface_mobilenet_0_25"
COMPONENT_ID = "model"


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> tuple[Path, Any]:
    """Return the audited MPK and the quantized model it was compiled from, which the fidelity check executes."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")

        sample_count = int(parameters["calibration_samples"])
        logging.info("Calibrating %s with %d sample(s)", profile_id, sample_count)
        images = prepare_calibration_data(dataset, sample_count)
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): images}))

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build_dir:
        importer = onnx_source(
            str(source), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NCHW", flexible_batch_size=True
        )
        loaded = load_model(importer, target=gen2_target)

        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization_config(parameters),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )

        quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())

        compiled = find_one_mpk(build_dir / "mpk")
        audit_float32_single_mla_mpk(compiled, {INPUT: INPUT_SHAPE}, [OUTPUT_SHAPES[name] for name in OUTPUTS])
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive, quantized


def measure_fidelity(source: Path, quantized: Any, profile_id: str, dataset: Path, output_dir: Path) -> None:
    """Compare the quantized model's nine heads with the ONNX source's on the declared images, as fidelity.json."""
    session = open_session(source)
    compared = []

    for sample in fidelity_samples(dataset):
        expected = session.run(OUTPUTS, {INPUT: sample.transpose(2, 0, 1)[None]})
        executed = quantized.execute(inputs={InputName(INPUT): sample[None]}, use_jax=True)
        # Copied, because the compiler may reuse an output's storage on the next execute.
        compared.append(pair_outputs(expected, [np.array(output) for output in executed]))

    write_fidelity_report(MODEL_DIR, profile_id, compared, output_dir)


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    (model,) = arguments.models
    archive, quantized = compile_model(model, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)

    measure_fidelity(model, quantized, arguments.build_profile, arguments.fidelity_dataset, arguments.output_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
