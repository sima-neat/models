#!/usr/bin/env python3
"""Compile the converted MiDaS v2.1 Small ONNX into a Modalix MPK and measure its numerical fidelity.

See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.apis.model import Model as AfeModel
from afe.core.utils import convert_data_generator_to_iterable
from afe.ir.tensor_type import ScalarType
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
from model_utils.fidelity import measure_fidelity
from quantize import quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import INPUT_SHAPE, OUTPUT, OUTPUT_SHAPE

LOG = logging.getLogger("midas_v21_small.compile")
MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "midas_v21_small"
COMPONENT_ID = "model"


def compile_model(source: Path, component_dir: Path, profile_id: str, dataset: Path | None) -> tuple[Path, AfeModel]:
    """Quantize and compile the converted graph, returning the audited MPK and the reloaded model."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    # Resolved first, so an unsupported precision stops before any output exists.
    config = quantization_config(parameters)

    input_name = str(parameters["input_name"])
    input_shape = tuple(int(value) for value in parameters["input_shape"])
    if input_shape != INPUT_SHAPE:
        raise ValueError(f"unsupported MiDaS v2.1 Small input shape: {input_shape}")

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")

        sample_count = int(parameters["calibration_samples"])
        LOG.info("Loading %d representative calibration samples", sample_count)
        images = prepare_calibration_data(dataset, sample_count)
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(input_name): images}))

    component_dir.mkdir(parents=True, exist_ok=False)
    # The compiler writes its MPK into build_dir, which is removed on any exit, so only an audited MPK reaches
    # component_dir. The saved .sima stays there beside it.
    with temporary_build_dir() as build_dir:
        importer = onnx_source(str(source), {input_name: input_shape}, {input_name: ScalarType.float32})
        loaded = load_model(importer, target=gen2_target)

        model_name = f"{MODEL_ID}_{profile_id}"
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=config,
            model_name=model_name,
            log_level=compiler_log_level(),
        )

        # Compilation and fidelity use the saved and reloaded model. The cycle stays until a compile shows it changes
        # neither the MPK nor the fidelity.
        quantized.save(model_name=model_name, output_directory=str(component_dir))
        saved = AfeModel.load(model_name=f"{model_name}.sima", network_directory=str(component_dir))
        saved.compile(output_path=str(build_dir), log_level=compiler_log_level())

        compiled = find_one_mpk(build_dir)
        # INT8 activations end in a dequantize and BF16 activations in a cast, so every build returns float32 depth.
        output_kernel = "dequantization_transform" if parameters["precision"] == "w8a8" else "cast_transform"
        audit_float32_single_mla_mpk(compiled, {input_name: input_shape}, [OUTPUT_SHAPE], output_kernel=output_kernel)
        archive = component_dir / compiled.name
        shutil.copy2(compiled, archive)

    return archive, saved


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    (source,) = arguments.models
    profile_id, output_dir = arguments.build_profile, arguments.output_dir

    archive, quantized = compile_model(source, output_dir / COMPONENT_ID, profile_id, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)

    input_name = str(component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)["input_name"])
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    samples = fidelity_samples(arguments.fidelity_dataset, selection)
    measure_fidelity(MODEL_DIR, source, quantized, profile_id, samples, input_name, [OUTPUT], output_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
