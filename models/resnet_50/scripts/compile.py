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
import math
import shutil
from pathlib import Path

from afe.apis.defines import gen2_target
from afe.apis.loaded_net import load_model
from afe.apis.model import Model as AfeModel
from afe.ir.tensor_type import ScalarType
from afe.load.importers.general_importer import onnx_source
from calibration import fidelity_samples, prepare_calibration_data
from model_utils.compile import (
    audit_single_mla_mpk,
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from model_utils.fidelity import compare_with_onnx, write_fidelity_report
from quantize import quantization_config

LOG = logging.getLogger("resnet_50.compile")
MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "resnet_50"
COMPONENT_ID = "model"


def compile_model(source: Path, component_dir: Path, profile_id: str, dataset: Path | None) -> tuple[AfeModel, str]:
    """Quantize and compile the pinned graph for one build profile, and return the reloaded quantized model
    with its input name for the fidelity comparison."""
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
        calibration_data = prepare_calibration_data(dataset, sample_count, input_name)

    component_dir.mkdir(parents=True, exist_ok=False)
    # The saved .sima stays in component_dir, beside the MPK as before. The compiler writes its MPK into build_dir,
    # which is removed on any exit, so only an audited MPK reaches component_dir.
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

        archive = find_one_mpk(build_dir)
        # The whole classifier runs on one MLA segment between EV74 conversions, and returns 1000 float32 logits: INT8
        # activations end in a dequantize, BF16 activations in a cast.
        audit_single_mla_mpk(
            archive,
            input_bytes={input_name: math.prod(input_shape) * 4},
            output_bytes=[1000 * 4],
            output_kernel="dequantization_transform" if parameters["precision"] == "w8a8" else "cast_transform",
        )
        published = Path(shutil.copy2(archive, component_dir / archive.name))
    print(f"Compiled MPK: {published}", flush=True)
    return saved, input_name


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    (model,) = arguments.models

    component_dir = arguments.output_dir / COMPONENT_ID
    candidate, input_name = compile_model(model, component_dir, arguments.build_profile, arguments.dataset)
    compared = compare_with_onnx(
        model, candidate, fidelity_samples(arguments.fidelity_dataset), input_name, ["logits"]
    )
    write_fidelity_report(MODEL_DIR, arguments.build_profile, compared, arguments.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
