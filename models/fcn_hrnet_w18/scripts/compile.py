#!/usr/bin/env python3
"""Compile the converted FCN-HRNet-W18 ONNX into one Modalix MPK and measure its numerical fidelity.

See docs/getting-started.md for environment setup and compile commands.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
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
from quantize import quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import CLASS_COUNT, INPUT, INPUT_SHAPE, OUTPUT, OUTPUT_SHAPE

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "fcn_hrnet_w18"
COMPONENT_ID = "model"


def compile_model(source: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> tuple[Path, Any]:
    """Quantize and compile one build profile and return its audited MPK and quantized model."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    # Resolved first, so an unsupported precision stops before any output exists.
    config = quantization_config(parameters)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"{profile_id} requires --dataset: a dataset-registry archive or an equivalent directory")

        samples = prepare_calibration_data(dataset, int(parameters["calibration_samples"]))
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples}))

    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)

    with temporary_build_dir() as build_dir:
        importer = onnx_source(str(source), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NCHW")
        loaded = load_model(importer, target=gen2_target)

        logging.info("Quantizing %s", parameters["precision"])
        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=config,
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
        # Drop one of these options only after a compile without it gives the same MPK and fidelity.
        quantized.compile(
            output_path=str(build_dir),
            batch_size=1,
            compress=True,
            log_level=compiler_log_level(),
            tessellate_parameters=None,
            l2_caching_mode=L2CachingMode.NONE,
        )

        compiled = find_one_mpk(build_dir)
        # INT8 activations end in a dequantize and BF16 activations in a cast, so every build returns float32 logits.
        output_kernel = "dequantization_transform" if parameters["precision"] == "w8a8" else "cast_transform"
        audit_float32_single_mla_mpk(compiled, {INPUT: INPUT_SHAPE}, [OUTPUT_SHAPE], output_kernel=output_kernel)
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive, quantized


def measure_fidelity(
    source: Path, quantized: Any, samples: Sequence[np.ndarray], profile_id: str, output_dir: Path
) -> dict[str, Any]:
    """Compare the quantized graph's logits and per-pixel classes with the ONNX source and write fidelity.json."""
    reference = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    compared = []
    agreeing = pixels = 0

    for sample in samples:
        expected = reference.run(None, {INPUT: sample.transpose(2, 0, 1)[None]})[0]
        actual = logits_to_nchw(quantized.execute(inputs={InputName(INPUT): sample[None]}, use_jax=True))
        compared.append({OUTPUT: (expected, actual)})
        agreeing += int(np.sum(actual.argmax(1) == expected.argmax(1)))
        pixels += expected.shape[2] * expected.shape[3]

    # The fidelity schema holds only the numerical metrics, so the class agreement goes to the log.
    logging.info("Per-pixel class agreement with the ONNX source: %.4f over %d images", agreeing / pixels, len(samples))

    return write_fidelity_report(MODEL_DIR, profile_id, compared, output_dir)


def logits_to_nchw(outputs: Any) -> np.ndarray:
    """Return the quantized logits in the ONNX NCHW order. The compiler returns them channels-last."""
    logits = np.asarray(outputs[0], dtype=np.float64)
    if logits.shape == (1, *OUTPUT_SHAPE[2:], CLASS_COUNT):
        logits = logits.transpose(0, 3, 1, 2)

    if logits.shape != tuple(OUTPUT_SHAPE):
        raise RuntimeError(f"unexpected logits shape {logits.shape}")

    return logits


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # force replaces any handler an import installed first, which would otherwise drop these lines from the job log.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    (model,) = arguments.models
    archive, quantized = compile_model(model, arguments.output_dir, arguments.build_profile, arguments.dataset)
    print(f"Compiled MPK: {archive}", flush=True)

    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    logging.info("Measuring numerical fidelity on %d images", selection["samples"])
    samples = fidelity_samples(arguments.fidelity_dataset, selection)
    measure_fidelity(model, quantized, samples, arguments.build_profile, arguments.output_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
