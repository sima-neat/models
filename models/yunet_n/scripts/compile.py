#!/usr/bin/env python3
"""Compile YuNet-n's converted raw-head ONNX into one Modalix MPK and measure its numerical fidelity.

See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.apis.model import L2CachingMode
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import fidelity_samples, prepare_calibration_data
from model_registry.model import load_model as load_metadata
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
from utils.compile_helpers import head_maps_nchw

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "yunet_n"
COMPONENT_ID = "model"


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> tuple[Path, Any]:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    # Resolved first, so an unsupported precision stops before any output exists.
    config = quantization_config(parameters)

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
        importer = onnx_source(str(source), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NCHW")
        loaded = load_model(importer, target=gen2_target)

        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=config,
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
        quantized.compile(
            output_path=str(build_dir / "mpk"),
            batch_size=1,
            compress=True,
            log_level=compiler_log_level(),
            tessellate_parameters=None,
            l2_caching_mode=L2CachingMode.NONE,
        )

        compiled = find_one_mpk(build_dir / "mpk")
        audit_float32_single_mla_mpk(compiled, {INPUT: INPUT_SHAPE}, [OUTPUT_SHAPES[name] for name in OUTPUTS])
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive, quantized


def measure_fidelity(source: Path, candidate: Any, dataset: Path, profile_id: str, output_dir: Path) -> None:
    """Compare the quantized graph's 12 head maps with the converted ONNX on WIDER FACE training images."""
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    samples = fidelity_samples(dataset, selection)
    reference = open_session(source)

    compared = []
    for sample in samples:
        expected = reference.run(OUTPUTS, {INPUT: sample.transpose(2, 0, 1)[None]})
        actual = head_maps_nchw(candidate.execute(inputs={InputName(INPUT): sample[None]}, use_jax=True))
        compared.append({name: pair for name, pair in zip(OUTPUTS, zip(expected, actual, strict=True), strict=True)})

    write_fidelity_report(MODEL_DIR, profile_id, compared, output_dir, reference="Converted ONNX (ONNX Runtime)")


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # force replaces any handler an import installed first, which would otherwise drop these lines from the job log.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    (source,) = arguments.models
    archive, quantized = compile_model(source, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)

    measure_fidelity(source, quantized, arguments.fidelity_dataset, arguments.build_profile, arguments.output_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
