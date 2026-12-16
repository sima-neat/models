#!/usr/bin/env python3
"""Compile the BlazePose GHUM Heavy landmark graph the conversion publishes into one Modalix MPK.

Before compilation, compare the quantized graph with the converted ONNX on the crops model.yaml selects.
Check all three outputs, the pose probability and the visibility and presence of each of the 33 landmarks.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from afe.apis.defines import (
    BiasCorrectionType,
    HistogramMSEMethod,
    InputName,
    QuantizationParams,
    SkipCalibration,
    bfloat16_scheme,
    gen2_target,
    quantization_scheme,
)
from afe.apis.loaded_net import load_model
from afe.apis.model import L2CachingMode
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import calibration_images, fidelity_people, person_crops
from model_registry.compile_script import compiler_log_level, component_parameters, parse_arguments, read_mpk_manifest
from model_registry.fidelity import write_fidelity_report
from model_registry.model import load_model as load_metadata
from scores import pose_probability
from sima_utils.data.data_generator import DataGenerator
from surgery import INPUT, INPUT_SHAPE, OUTPUT_SHAPES, OUTPUTS, POSE_LOGIT

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "blazepose_ghum_heavy"
COMPONENT_ID = "model"
# MPK manifests record each public tensor's size in bytes; the MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [math.prod(OUTPUT_SHAPES[name]) * 4 for name in OUTPUTS]
# What numerical fidelity compares the quantized graph with.
REFERENCE = "Converted ONNX, cut to its landmark outputs by surgery.py (ONNX Runtime)"
# Identity holds 39 records of x, y, z, visibility logit and landmark presence logit, and records 0 to 32 are the
# landmarks. x and y rule Identity's cosine, which stays above 0.99 when every logit is negated, so fidelity also
# compares the sigmoid of each logit channel of the landmarks on its own.
RECORD_VALUES = 5
LANDMARKS = 33
LANDMARK_SCORES = {"Identity.visibility": 3, "Identity.landmark_presence": 4}


def _quantization(precision: str, calibration_bins: int | None) -> QuantizationParams:
    """The compiler's activation and weight formats for a precision. Only INT8 activations need calibration."""
    if precision == "w8a8":
        return QuantizationParams(
            # Histogram MSE picks each activation range from the calibration people.
            calibration_method=HistogramMSEMethod(calibration_bins),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            biascorr_type=BiasCorrectionType.REGULAR,
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"unsupported precision: {precision}")


def fidelity_samples(dataset: Path) -> np.ndarray:
    """The person crops model.yaml selects for the fidelity comparison, as one NHWC float32 batch."""
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    people = fidelity_people(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    return person_crops(dataset, people)


def landmark_scores(identity: np.ndarray) -> dict[str, np.ndarray]:
    """The sigmoid of each landmark's visibility and presence logits in an Identity output, by fidelity name."""
    records = identity.reshape(-1, RECORD_VALUES)[:LANDMARKS].astype(np.float64)
    # tanh, because exp overflows on a large negative logit.
    return {name: 0.5 * (1 + np.tanh(records[:, channel] / 2)) for name, channel in LANDMARK_SCORES.items()}


def fidelity_pairs(source: Path, quantized: Any, samples: np.ndarray) -> list[dict[str, tuple[np.ndarray, ...]]]:
    """Pair each sample's outputs of the converted ONNX with the quantized graph's, and their landmark scores,
    for write_fidelity_report.

    model_registry.fidelity.compare_with_onnx feeds the ONNX channels first, and this ONNX takes its crop channels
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


def audit_mpk(archive: Path) -> None:
    """Require the whole network on one MLA segment, with no host code, and the declared interface."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    mla_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() == "MLA"]
    host_plugins = [plugin for plugin in plugins if str(plugin.get("processor", "")).upper() in {"A65", "APU"}]
    if len(elfs) != 1 or len(mla_plugins) != 1 or shared_objects or host_plugins:
        raise RuntimeError(
            f"invalid MPK: MLA={len(mla_plugins)}, ELF={len(elfs)}, host={len(host_plugins)}, "
            f"shared_objects={shared_objects}"
        )
    inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    if inputs != INPUT_BYTES:
        raise RuntimeError(f"MPK input interface mismatch: {inputs}")
    terminal = plugins[-1] if plugins else {}
    kernel = str(terminal.get("config_params", {}).get("kernel", ""))
    outputs = [node.get("size") for node in terminal.get("output_nodes", [])]
    if kernel != "pass_through" or outputs != OUTPUT_BYTES:
        raise RuntimeError(f"MPK output interface mismatch: {outputs}")


def quantize(source: Path, profile_id: str, dataset: Path | None) -> Any:
    """Quantize the converted graph, calibrating only when the profile asks."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    calibration_bins = int(parameters["calibration_bins"]) if "calibration_bins" in parameters else None
    quantization = _quantization(str(parameters["precision"]), calibration_bins)
    calibration_data = None
    if "calibration_samples" in parameters:
        if dataset is None:
            raise ValueError(f"build profile {profile_id} calibrates, so it requires --dataset from dataset-registry")
        samples = calibration_images(dataset, int(parameters["calibration_samples"]))
        logging.info("Calibrating %s with %d person crop(s)", profile_id, len(samples))
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): samples}))
    importer = onnx_source(str(source), shape_dict={INPUT: tuple(INPUT_SHAPE)}, layout="NHWC", flexible_batch_size=True)
    loaded = load_model(importer, target=gen2_target)
    try:
        return loaded.quantize(
            calibration_data=calibration_data,
            quantization_config=quantization,
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
    except SystemExit as error:
        # The Model Compiler reports a failed quantization by raising SystemExit, which would exit with status 0.
        raise RuntimeError(f"Model Compiler failed to quantize {MODEL_ID} {profile_id}") from error


def compile_model(quantized: Any, build_dir: Path, component_dir: Path, profile_id: str) -> Path:
    """Compile the quantized graph into one MPK, audit it, and copy it into component_dir."""
    try:
        quantized.compile(
            output_path=str(build_dir / "mpk"),
            batch_size=1,
            compress=True,
            log_level=compiler_log_level(),
            tessellate_parameters=None,
            l2_caching_mode=L2CachingMode.NONE,
        )
    except SystemExit as error:
        raise RuntimeError(f"Model Compiler failed to compile {MODEL_ID} {profile_id}") from error
    archives = sorted((build_dir / "mpk").glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one MPK, found {len(archives)}")
    audit_mpk(archives[0])
    component_dir.mkdir()
    archive = component_dir / archives[0].name
    shutil.copyfile(archives[0], archive)
    return archive


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    # Importing the Model Compiler configures the root logger, so the recipe's INFO lines need force.
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    profile_id = arguments.build_profile
    (model,) = arguments.models
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        build_dir = Path(temporary)
        quantized = quantize(model, profile_id, arguments.dataset)
        # Before the MLA compile, so a broken quantization shows early.
        compared = fidelity_pairs(model, quantized, fidelity_samples(arguments.fidelity_dataset))
        arguments.output_dir.mkdir(parents=True, exist_ok=False)
        write_fidelity_report(MODEL_DIR, profile_id, compared, arguments.output_dir, reference=REFERENCE)
        archive = compile_model(quantized, build_dir, arguments.output_dir / COMPONENT_ID, profile_id)
    logging.info("Compiled MPK: %s", archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
