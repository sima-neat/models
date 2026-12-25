#!/usr/bin/env python3
"""Compile the converted ViT-B/16 ONNX into a Modalix MPK and measure its numerical fidelity.

See docs/getting-started.md for environment setup and commands.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from afe.apis.defines import gen2_target
from afe.apis.loaded_net import load_model
from afe.apis.model import Model as AfeModel
from afe.ir.tensor_type import ScalarType
from afe.load.importers.general_importer import onnx_source
from calibration import fidelity_samples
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
from surgery import OUTPUT

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "vit_b_16"
COMPONENT_ID = "model"
CLASSES = 1000


def compile_model(source: Path, component_dir: Path, profile_id: str) -> tuple[Path, AfeModel]:
    """Quantize and compile the graph, returning the audited MPK and reloaded model."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    # Resolved first, so an unsupported precision stops before any output exists.
    config = quantization_config(parameters)

    input_name = str(parameters["input_name"])
    input_shape = tuple(int(value) for value in parameters["input_shape"])
    if input_shape != (1, 3, 224, 224):
        raise ValueError(f"unsupported ViT-B/16 input shape: {input_shape}")

    component_dir.mkdir(parents=True, exist_ok=False)
    # The compiler writes its MPK into build_dir, which is removed on any exit, so only an audited MPK reaches
    # component_dir. The saved .sima stays there beside it.
    with temporary_build_dir() as build_dir:
        importer = onnx_source(str(source), {input_name: input_shape}, {input_name: ScalarType.float32})
        loaded = load_model(importer, target=gen2_target)

        model_name = f"{MODEL_ID}_{profile_id}"
        quantized = loaded.quantize(
            calibration_data=None,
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
        # Both profiles keep BF16 activations and end in a cast to float32 logits.
        audit_float32_single_mla_mpk(
            compiled, {input_name: input_shape}, [(1, CLASSES)], output_kernel="cast_transform"
        )
        archive = component_dir / compiled.name
        shutil.copy2(compiled, archive)

    return archive, saved


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # The compiler's imports already give the root logger a handler, which a plain basicConfig would keep.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    (source,) = arguments.models
    profile_id, output_dir = arguments.build_profile, arguments.output_dir

    archive, quantized = compile_model(source, output_dir / COMPONENT_ID, profile_id)
    print(f"Compiled MPK: {archive}", flush=True)

    input_name = str(component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)["input_name"])
    samples = fidelity_samples(arguments.fidelity_dataset)
    measure_fidelity(MODEL_DIR, source, quantized, profile_id, samples, input_name, [OUTPUT], output_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
