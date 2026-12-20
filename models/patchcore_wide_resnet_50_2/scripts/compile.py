#!/usr/bin/env python3
"""Compile PatchCore's Wide ResNet-50-2 patch feature extractor, which surgery.py exported up to layer3 with the
pooled and concatenated patch features, into one Modalix MPK and measure its numerical fidelity.

Numerical fidelity compares the quantized graph's patch features with the converted model.onnx in ONNX Runtime, on a
span of a seeded order of the imagenet-2012 cal images, before the MLA compile. The w8a8 build calibrates on the first
images of the same order.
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
from afe.apis.defines import (
    CalibrationMethod,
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
from calibration import load_images, select_names
from model_registry.compile_script import compiler_log_level, component_parameters, parse_arguments, read_mpk_manifest
from model_registry.fidelity import write_fidelity_report
from model_registry.model import load_model as load_metadata
from sima_utils.data.data_generator import DataGenerator
from surgery import INPUT, INTERFACE, OUTPUTS

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = MODEL_DIR.name
COMPONENT_ID = "model"
# The seed of the imagenet-2012 cal order that calibration draws from, the one numerical_fidelity declares.
CALIBRATION_SEED = 42
# MPK manifests record each public tensor's size in bytes; the MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INTERFACE[INPUT]) * 4}
OUTPUT_BYTES = [math.prod(INTERFACE[name]) * 4 for name in OUTPUTS]


def _quantization(precision: str) -> QuantizationParams:
    """The compiler's activation and weight formats for a precision. Only INT8 activations need calibration."""
    if precision == "w8a8":
        return QuantizationParams(
            # MSE picks each activation range from the calibration images, as models/wide_resnet_50_2 does.
            calibration_method=CalibrationMethod.from_str("mse"),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"this recipe supports only the declared w16a16 and w8a8 builds, not {precision!r}")


def calibration_data(parameters: dict[str, Any], dataset: Path | None) -> Any:
    """The w8a8 calibration images, the first calibration_samples of the seeded cal order; None for BF16."""
    if "calibration_samples" not in parameters:
        return None
    if dataset is None:
        raise ValueError("the INT8 build requires --dataset from dataset-registry")
    names = select_names(dataset, CALIBRATION_SEED, 0, int(parameters["calibration_samples"]))
    logging.info("Calibrating with %d sample(s)", len(names))
    return convert_data_generator_to_iterable(DataGenerator({InputName(INPUT): load_images(dataset, names)}))


def quantize(source: Path, profile_id: str, dataset: Path | None) -> Any:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    quantization = _quantization(str(parameters["precision"]))
    importer = onnx_source(str(source), shape_dict={INPUT: tuple(INTERFACE[INPUT])}, layout="NCHW")
    loaded = load_model(importer, target=gen2_target)
    try:
        return loaded.quantize(
            calibration_data=calibration_data(parameters, dataset),
            quantization_config=quantization,
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
    except SystemExit as error:
        # AFE reports a failed quantization by raising SystemExit, which would exit with status 0.
        raise RuntimeError(f"Model Compiler failed to quantize {MODEL_ID} {profile_id}") from error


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
        raise RuntimeError(f"MPK input interface mismatch: {inputs}, expected {INPUT_BYTES}")
    outputs = [node.get("size") for node in (plugins[-1] if plugins else {}).get("output_nodes", [])]
    if outputs != OUTPUT_BYTES:
        raise RuntimeError(f"MPK output interface mismatch: {outputs}, expected {OUTPUT_BYTES}")


def compile_model(quantized: Any, component_dir: Path) -> Path:
    component_dir.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        build_dir = Path(temporary)
        try:
            quantized.compile(
                output_path=str(build_dir),
                batch_size=1,
                compress=True,
                log_level=compiler_log_level(),
                tessellate_parameters=None,
                l2_caching_mode=L2CachingMode.NONE,
            )
        except SystemExit as error:
            raise RuntimeError(f"Model Compiler failed to compile {MODEL_ID}") from error
        archives = sorted(build_dir.glob("*_mpk.tar.gz"))
        if len(archives) != 1:
            raise RuntimeError(f"expected exactly one MPK archive, found {len(archives)} in {build_dir}")
        audit_mpk(archives[0])
        archive = component_dir / archives[0].name
        shutil.copyfile(archives[0], archive)
    return archive


def fidelity_samples(dataset: Path) -> np.ndarray:
    """The preprocessed cal images model.yaml declares for the fidelity comparison."""
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = select_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    return load_images(dataset, names)


def patch_features(outputs: Any) -> np.ndarray:
    """The quantized graph's patch features in the ONNX NCHW order. The compiler returns them channels-last, and
    model_registry.fidelity.compare_with_onnx would only reshape a 1x28x28x1536 output to 1x1536x28x28, which
    scrambles it, so this recipe pairs the outputs itself."""
    (features,) = outputs
    # Copied, because the compiler may reuse an output's storage on the next execute.
    features = np.array(features)
    shape = INTERFACE[OUTPUTS[0]]
    if features.shape == (shape[0], *shape[2:], shape[1]):
        features = features.transpose(0, 3, 1, 2)
    if list(features.shape) != shape:
        raise RuntimeError(f"unexpected patch feature shape {features.shape}, expected {shape}")
    return features


def compare_with_onnx(source: Path, quantized: Any, samples: np.ndarray) -> list[dict[str, Any]]:
    """Each sample's patch features from the ONNX source in ONNX Runtime and from the quantized graph."""
    import onnxruntime

    session = onnxruntime.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    compared = []
    for sample in samples:
        (expected,) = session.run(None, {INPUT: sample.transpose(2, 0, 1)[None]})
        actual = patch_features(quantized.execute(inputs={InputName(INPUT): sample[None]}, use_jax=True))
        compared.append({OUTPUTS[0]: (expected, actual)})
    return compared


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    (model,) = arguments.models
    quantized = quantize(model, arguments.build_profile, arguments.dataset)
    # Before the MLA compile, so a broken quantization shows early.
    compared = compare_with_onnx(model, quantized, fidelity_samples(arguments.fidelity_dataset))
    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    write_fidelity_report(MODEL_DIR, arguments.build_profile, compared, arguments.output_dir)
    archive = compile_model(quantized, arguments.output_dir / COMPONENT_ID)
    logging.info("Compiled MPK: %s", archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
