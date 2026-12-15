#!/usr/bin/env python3
"""Prepare the converted SlowFast R50 4x16 ONNX with surgery.py, compile one Modalix MPK, and measure fidelity."""

from __future__ import annotations

import logging
import math
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime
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
from afe.apis.model import Model as AfeModel
from afe.core.utils import convert_data_generator_to_iterable
from afe.ir.tensor_type import ScalarType
from afe.load.importers.general_importer import onnx_source
from calibration import calibration_clips, read_clips, seeded_names, stacked_pathways
from model_registry.compile_script import compiler_log_level, component_parameters, parse_arguments, read_mpk_manifest
from model_registry.fidelity import write_fidelity_report
from model_registry.model import load_model as load_metadata
from sima_utils.data.data_generator import DataGenerator
from surgery import FAST_INPUT, INPUT_SHAPES, OUTPUT, OUTPUT_SHAPE, SLOW_INPUT, prepare_model

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "slowfast_r50_4x16"
COMPONENT_ID = "model"
# MPK manifests record each public tensor's size in bytes; the MPK keeps the ONNX float32 interface.
INPUT_BYTES = {name: math.prod(shape) * 4 for name, shape in INPUT_SHAPES.items()}
OUTPUT_BYTES = [math.prod(OUTPUT_SHAPE) * 4]


def _quantization(precision: str) -> QuantizationParams:
    """The compiler's activation and weight formats for a precision. Only INT8 activations need calibration."""
    if precision == "w8a8":
        return QuantizationParams(
            # MSE picks each activation range from the calibration clips.
            calibration_method=CalibrationMethod.from_str("mse"),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        )
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"unsupported precision {precision!r}")


def pathway_inputs(clips: np.ndarray) -> dict[InputName, np.ndarray]:
    """The compiler's two inputs for clips in (N, T, H, W, C) order, each (N, T*H, W, C) channels last."""
    slow, fast = stacked_pathways(clips)
    return {InputName(SLOW_INPUT): slow, InputName(FAST_INPUT): fast}


def audit_mpk(archive: Path) -> None:
    """Require one MLA segment with only EV74 stages around it, no A65 code, and the declared interface."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = sorted(manifest.get("plugins", []), key=lambda item: item.get("sequence", 0))
    processors = Counter(str(plugin.get("processor", "")).upper() for plugin in plugins)
    if len(elfs) != 1 or processors["MLA"] != 1 or set(processors) - {"MLA", "EV74"} or shared_objects:
        raise RuntimeError(
            f"invalid MPK: processors={dict(processors)}, ELF={len(elfs)}, shared_objects={shared_objects}"
        )
    inputs = {node.get("name"): node.get("size") for node in manifest.get("input_nodes", [])}
    if inputs != INPUT_BYTES:
        raise RuntimeError(f"MPK input interface mismatch: {inputs}")
    outputs = [node.get("size") for node in plugins[-1].get("output_nodes", [])]
    if outputs != OUTPUT_BYTES:
        raise RuntimeError(f"MPK output interface mismatch: {outputs}")


def compile_model(graph: Path, build_dir: Path, output_dir: Path, profile_id: str, dataset: Path | None) -> AfeModel:
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    precision = str(parameters["precision"])
    quantization = _quantization(precision)
    calibration_data = None
    if precision == "w8a8":
        if dataset is None:
            raise ValueError("the INT8 build requires --dataset from dataset-registry")
        clips = calibration_clips(dataset, int(parameters["calibration_samples"]))
        logging.info("Calibrating %s with %d clip(s)", precision, len(clips))
        calibration_data = convert_data_generator_to_iterable(DataGenerator(pathway_inputs(clips)))
    component_dir = output_dir / COMPONENT_ID
    component_dir.mkdir(parents=True, exist_ok=False)

    importer = onnx_source(
        str(graph),
        {name: tuple(shape) for name, shape in INPUT_SHAPES.items()},
        {name: ScalarType.float32 for name in INPUT_SHAPES},
    )
    loaded = load_model(importer, target=gen2_target)
    quantized = loaded.quantize(
        calibration_data, quantization, model_name=f"{MODEL_ID}_{profile_id}", log_level=compiler_log_level()
    )
    quantized.compile(output_path=str(build_dir / "mpk"), log_level=compiler_log_level())
    archives = sorted((build_dir / "mpk").glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected one MPK, found {len(archives)}")
    audit_mpk(archives[0])
    archive = component_dir / archives[0].name
    shutil.copyfile(archives[0], archive)
    logging.info("Compiled MPK: %s", archive)
    return quantized


def fidelity_samples(dataset: Path) -> list[np.ndarray]:
    """The center views of the calibration videos model.yaml selects for the fidelity comparison."""
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = seeded_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    return read_clips(dataset, names)


def compare_with_graph(
    graph: Path, quantized: AfeModel, clips: list[np.ndarray]
) -> list[dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Each clip's logits from the cut ONNX graph and from the quantized model, paired for the fidelity report."""
    session = onnxruntime.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    compared = []
    for clip in clips:
        inputs = pathway_inputs(clip[None])
        # ONNX takes (N, C, T*H, W); the compiler takes the same inputs channels last.
        (expected,) = session.run(None, {str(name): value.transpose(0, 3, 1, 2) for name, value in inputs.items()})
        (actual,) = quantized.execute(inputs=inputs, use_jax=True)
        # Copied, because the compiler may reuse an output's storage on the next execute.
        compared.append({OUTPUT: (expected, np.array(actual).reshape(expected.shape))})
    return compared


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    with tempfile.TemporaryDirectory(prefix=f"{MODEL_ID}-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        build_dir = Path(temporary)
        graph = prepare_model(arguments.model, build_dir / "graphs")
        quantized = compile_model(graph, build_dir, arguments.output_dir, arguments.build_profile, arguments.dataset)
        compared = compare_with_graph(graph, quantized, fidelity_samples(arguments.fidelity_dataset))
    write_fidelity_report(MODEL_DIR, arguments.build_profile, compared, arguments.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
