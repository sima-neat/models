#!/usr/bin/env python3
"""Compile the converted MiDaS v2.1 Small ONNX into a Modalix MPK and measure its numerical fidelity.

surgery.py first moves each RefineNet projection ahead of its upsample, an exact rewrite; fidelity compares the
compiled graph with the converted ONNX as published.
"""

from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import numpy as np
from afe.apis.defines import (
    CalibrationMethod,
    QuantizationParams,
    SkipCalibration,
    bfloat16_scheme,
    gen2_target,
    quantization_scheme,
)
from afe.apis.loaded_net import load_model
from afe.apis.model import Model as AfeModel
from afe.core.utils import convert_data_generator_to_iterable
from afe.ir.tensor_type import ScalarType
from afe.load.importers.general_importer import onnx_source
from calibration import HEIGHT, WIDTH, calibration_samples, fidelity_names, preprocess_image
from model_inputs.images import read_images
from model_registry.compile_script import compiler_log_level, component_parameters, parse_arguments, read_mpk_manifest
from model_registry.fidelity import compare_with_onnx, write_fidelity_report
from model_registry.model import load_model as load_metadata
from sima_utils.data.data_generator import DataGenerator
from surgery import INPUT, INPUT_SHAPE, OUTPUT, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "midas_v21_small"
COMPONENT_ID = "model"
# MPK manifests record each public tensor's size in bytes; the MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INPUT_SHAPE) * 4}
OUTPUT_BYTES = [HEIGHT * WIDTH * 4]


def _quantization(precision: str) -> QuantizationParams:
    """The compiler's activation and weight formats for a precision. Only INT8 activations need calibration."""
    if precision == "w8a8":
        return QuantizationParams(
            # MSE picks each activation range from the calibration images.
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
    raise ValueError(f"unsupported precision {precision!r}")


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
    outputs = [node.get("size") for node in (plugins[-1] if plugins else {}).get("output_nodes", [])]
    if outputs != OUTPUT_BYTES:
        raise RuntimeError(f"MPK output interface mismatch: {outputs}")


def compile_model(source: Path, component_dir: Path, profile_id: str, dataset: Path | None) -> AfeModel:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    precision = str(parameters.get("precision"))
    # Fails on an unsupported precision before anything is written.
    quantization = _quantization(precision)

    input_name = str(parameters["input_name"])
    input_shape = tuple(int(value) for value in parameters["input_shape"])
    if input_shape != (1, 3, HEIGHT, WIDTH):
        raise ValueError(f"unsupported MiDaS v2.1 Small input shape: {input_shape}")

    data = None
    if precision == "w8a8":
        if dataset is None:
            raise ValueError("the INT8 build requires --dataset from dataset-registry")
        sample_count = int(parameters["calibration_samples"])
        print(f"Calibrating on {sample_count} nyu-depth-v2 cal images", flush=True)
        data = convert_data_generator_to_iterable(
            DataGenerator({input_name: calibration_samples(dataset, sample_count)})
        )

    component_dir.mkdir(parents=True, exist_ok=False)
    model_name = f"{MODEL_ID}_{profile_id}"
    # The rewritten graph is a build input only, so it stays out of the published outputs.
    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        prepared = prepare_model(source, Path(temporary) / "model.onnx")
        importer = onnx_source(str(prepared), {input_name: input_shape}, {input_name: ScalarType.float32})
        loaded = load_model(importer, target=gen2_target)
        quantized = loaded.quantize(data, quantization, model_name=model_name, log_level=compiler_log_level())
    quantized.save(model_name=model_name, output_directory=str(component_dir))
    saved = AfeModel.load(model_name=f"{model_name}.sima", network_directory=str(component_dir))
    saved.compile(output_path=str(component_dir), log_level=compiler_log_level())

    archives = sorted(component_dir.glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected exactly one MPK archive, found {len(archives)} in {component_dir}")
    audit_mpk(archives[0])
    print(f"Compiled MPK: {archives[0]}", flush=True)
    return saved


def fidelity_samples(dataset: Path) -> list[np.ndarray]:
    """The preprocessed calibration images model.yaml declares for the fidelity comparison."""
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = fidelity_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    images = read_images(dataset, names)
    return [preprocess_image(images[name]) for name in names]


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    component_dir = arguments.output_dir / COMPONENT_ID
    candidate = compile_model(arguments.model, component_dir, arguments.build_profile, arguments.dataset)
    input_name = str(component_parameters(MODEL_DIR, arguments.build_profile, COMPONENT_ID)["input_name"])
    compared = compare_with_onnx(
        arguments.model, candidate, fidelity_samples(arguments.fidelity_dataset), input_name, [OUTPUT]
    )
    write_fidelity_report(MODEL_DIR, arguments.build_profile, compared, arguments.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
