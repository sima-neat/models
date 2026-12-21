#!/usr/bin/env python3
"""Compile the BlazePose GHUM Heavy landmark graph the conversion publishes into one Modalix MPK.

See docs/getting-started.md for environment setup and commands.
"""

from __future__ import annotations

import logging
import shutil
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
from scores import pose_probability
from sima_utils.data.data_generator import DataGenerator
from surgery import INPUT, INPUT_SHAPE, OUTPUT_SHAPES, OUTPUTS, POSE_LOGIT

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "blazepose_ghum_heavy"
COMPONENT_ID = "model"
# What numerical fidelity compares the quantized graph with.
REFERENCE = "Converted ONNX, cut to its landmark outputs by surgery.py (ONNX Runtime)"
# Identity holds 39 records of x, y, z, visibility logit and landmark presence logit, and records 0 to 32 are the
# landmarks. x and y rule Identity's cosine, which stays above 0.99 when every logit is negated, so fidelity also
# compares the sigmoid of each logit channel of the landmarks on its own.
RECORD_VALUES = 5
LANDMARKS = 33
LANDMARK_SCORES = {"Identity.visibility": 3, "Identity.landmark_presence": 4}


def compile_model(
    source: Path, output_dir: Path, profile_id: str, dataset: Path | None, fidelity_dataset: Path
) -> Path:
    """Quantize the converted graph, compare it with the ONNX, compile it, and return the audited MPK."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)

    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"build profile {profile_id} calibrates, so it requires --dataset from dataset-registry")

        samples = prepare_calibration_data(dataset, int(parameters["calibration_samples"]))
        logging.info("Calibrating %s with %d person crop(s)", profile_id, len(samples))
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples}))

    output_dir.mkdir(parents=True, exist_ok=False)
    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir()

    with temporary_build_dir() as build_dir:
        importer = onnx_source(
            str(source), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NHWC", flexible_batch_size=True
        )
        loaded = load_model(importer, target=gen2_target)

        quantized = loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization_config(parameters),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )

        # Before the MLA compile, so a broken quantization shows early.
        compared = fidelity_pairs(source, quantized, fidelity_samples(fidelity_dataset))
        write_fidelity_report(MODEL_DIR, profile_id, compared, output_dir, reference=REFERENCE)

        quantized.compile(
            output_path=str(build_dir / "mpk"),
            batch_size=1,
            compress=True,
            log_level=compiler_log_level(),
            tessellate_parameters=None,
            l2_caching_mode=L2CachingMode.NONE,
        )

        compiled = find_one_mpk(build_dir / "mpk")
        # The whole network on one MLA segment, with no host code, and the converted graph's float32 interface.
        audit_float32_single_mla_mpk(compiled, {INPUT: INPUT_SHAPE}, [OUTPUT_SHAPES[name] for name in OUTPUTS])
        archive = component_dir / compiled.name
        shutil.copyfile(compiled, archive)

    return archive


def landmark_scores(identity: np.ndarray) -> dict[str, np.ndarray]:
    """The sigmoid of each landmark's visibility and presence logits in an Identity output, by fidelity name."""
    records = identity.reshape(-1, RECORD_VALUES)[:LANDMARKS].astype(np.float64)
    # tanh, because exp overflows on a large negative logit.
    return {name: 0.5 * (1 + np.tanh(records[:, channel] / 2)) for name, channel in LANDMARK_SCORES.items()}


def fidelity_pairs(source: Path, quantized: Any, samples: np.ndarray) -> list[dict[str, tuple[np.ndarray, ...]]]:
    """Pair each sample's outputs of the converted ONNX with the quantized graph's, and their landmark scores,
    for write_fidelity_report.

    model_utils.fidelity.compare_with_onnx feeds the ONNX channels first, and this ONNX takes its crop channels
    last, as the quantized graph does.
    """
    reference = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    compared = []
    for sample in samples:
        expected = reference.run(OUTPUTS, {INPUT: sample[None]})
        executed = quantized.execute(inputs={InputName(INPUT): sample[None]}, use_jax=True)
        # Copied, because the compiler may reuse an output's storage on the next execute.
        actual = [np.array(output) for output in executed]
        if [output.size for output in actual] != [output.size for output in expected]:
            raise RuntimeError(f"quantized outputs {[output.shape for output in actual]} do not follow {OUTPUTS}")
        pairs = {
            name: (value, output.reshape(value.shape))
            for name, value, output in zip(OUTPUTS, expected, actual, strict=True)
        }
        # Keep the error limit in probability units alongside the raw logit comparison.
        pairs[f"{POSE_LOGIT}.probability"] = tuple(pose_probability(value) for value in pairs[POSE_LOGIT])
        scores = [landmark_scores(value) for value in pairs["Identity"]]
        compared.append(pairs | {name: (scores[0][name], scores[1][name]) for name in LANDMARK_SCORES})
    return compared


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # Importing the Model Compiler configures the root logger, so the recipe's INFO lines need force.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)

    (model,) = arguments.models
    archive = compile_model(
        model, arguments.output_dir, arguments.build_profile, arguments.dataset, arguments.fidelity_dataset
    )
    print(f"Compiled MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
