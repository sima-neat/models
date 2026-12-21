#!/usr/bin/env python3
r"""Compile the pinned ResNet-50 ONNX source into a Modalix MPK and measure its numerical fidelity.

The source is compiler-ready, so the model has no conversion. Run it from the repository root in a Model Compiler
environment with this checkout installed (step 5 of docs/getting-started.md). Fetch the verified ONNX file with
model-registry and jq. Use the same ImageNet calibration set for both arguments. It can be an archive or a directory
with at least 20 .jpeg images in cal2012/. Calibration draws 20 images and fidelity draws 5. Both use seed 42 and
the two draws can overlap.

    source="$(model-registry fetch models/resnet_50 --json | jq -r .path)"
    calibration="$(model-registry fetch-calibration models/resnet_50 \
        --build-profile w8a8 --component model --json | jq -r .path)"

    python models/resnet_50/scripts/compile.py \
        --model "$source" \
        --build-profile w8a8 \
        --dataset "$calibration" \
        --fidelity-dataset "$calibration" \
        --output-dir build/resnet_50/w8a8

It writes these files under build/resnet_50/w8a8:

    model/resnet_50_w8a8.sima         the quantized model, reloaded for the compile and fidelity
    model/resnet_50_w8a8_mpk.tar.gz   the audited MPK
    fidelity.json                     the fidelity report, written after the compile

Pass the model folder to inference.py as the model package, and its MPK to the benchmarks as --mpk. For w16a16 and
w8a16, leave out --dataset: they read no calibration images, so a directory then needs only 5. The script stops when
model/ already exists in the output directory, including one a failed run left, so give each build its own --output-dir.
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
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from quantize import quantization_config
from sima_utils.data.data_generator import DataGenerator
from utils.compile_helpers import audit_mpk, measure_fidelity

LOG = logging.getLogger("resnet_50.compile")
MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "resnet_50"
COMPONENT_ID = "model"


def compile_model(source: Path, component_dir: Path, profile_id: str, dataset: Path | None) -> tuple[Path, AfeModel]:
    """Quantize and compile the pinned graph for one build profile.

    Returns the audited MPK and the quantized model it was compiled from, which main() compares with the ONNX.
    """
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    # Resolved first, so an unsupported precision stops before any output exists.
    config = quantization_config(parameters)

    input_name = str(parameters["input_name"])
    input_shape = tuple(int(value) for value in parameters["input_shape"])
    if input_shape != (1, 3, 224, 224):
        raise ValueError(f"unsupported ResNet-50 input shape: {input_shape}")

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
        audit_mpk(compiled, parameters)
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

    samples = fidelity_samples(arguments.fidelity_dataset)
    measure_fidelity(source, quantized, profile_id, samples, output_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
