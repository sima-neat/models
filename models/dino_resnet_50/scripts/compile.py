#!/usr/bin/env python3
"""Compile DINO ResNet-50's converted ONNX into a Modalix MPK and measure its numerical fidelity.

Numerical fidelity compares the quantized graph's outputs with the converted model.onnx in ONNX Runtime, on a span
of a seeded order of the imagenet-2012 cal images, before the MLA compile. Every build keeps BF16 activations, which
need no calibrated ranges.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from afe.apis.defines import (
    QuantizationParams,
    SkipCalibration,
    bfloat16_scheme,
    gen2_target,
    quantization_scheme,
)
from afe.apis.loaded_net import load_model
from afe.apis.model import L2CachingMode
from afe.load.importers.general_importer import onnx_source
from calibration import load_images, select_names
from model_registry.compile_script import compiler_log_level, component_parameters, parse_arguments, read_mpk_manifest
from model_registry.fidelity import compare_with_onnx, write_fidelity_report
from model_registry.model import load_model as load_metadata
from surgery import INPUT, INTERFACE, OUTPUTS

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = MODEL_DIR.name
COMPONENT_ID = "model"
# What numerical fidelity compares the quantized graph with.
REFERENCE = "Converted ONNX, torchvision's resnet50 without its classifier (ONNX Runtime)"
# MPK manifests record each public tensor's size in bytes; the MPK keeps the ONNX float32 interface.
INPUT_BYTES = {INPUT: math.prod(INTERFACE[INPUT]) * 4}
OUTPUT_BYTES = {name: math.prod(INTERFACE[name]) * 4 for name in OUTPUTS}


def _quantization(precision: str) -> QuantizationParams:
    """The compiler's activation and weight formats for a build."""
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each position's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"this recipe supports only the declared Modalix BF16-activation builds, not {precision!r}")


def quantize(source: Path, profile_id: str, precision: str) -> Any:
    importer = onnx_source(str(source), shape_dict={INPUT: tuple(INTERFACE[INPUT])}, layout="NCHW")
    loaded = load_model(importer, target=gen2_target)
    try:
        return loaded.quantize(
            calibration_data=None,
            quantization_config=_quantization(precision),
            model_name=f"{MODEL_ID}_{profile_id}",
            log_level=compiler_log_level(),
        )
    except SystemExit as error:
        # AFE reports a failed quantization or compile by raising SystemExit, which would exit with status 0.
        raise RuntimeError(f"Model Compiler failed to quantize {MODEL_ID} {profile_id}") from error


def audit_mpk(archive: Path) -> None:
    """Require one MLA plugin, no CPU plugins, and the model's input and outputs."""
    names, manifest = read_mpk_manifest(archive)
    elfs = [name for name in names if name.endswith(".elf")]
    shared_objects = [name for name in names if name.endswith(".so") or ".so." in name]
    plugins = manifest.get("plugins", [])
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
    # The MPK's outputs are the plugin outputs no other plugin reads, in the ONNX's output order. The compiler names
    # them after its last plugin (pass_through_out_0, pass_through_out_1), so their order and sizes identify them.
    consumed = {node.get("name") for plugin in plugins for node in plugin.get("input_nodes", [])}
    outputs = [
        (node.get("name"), node.get("size"))
        for plugin in plugins
        for node in plugin.get("output_nodes", [])
        if node.get("name") not in consumed
    ]
    if [size for _, size in outputs] != list(OUTPUT_BYTES.values()):
        raise RuntimeError(f"MPK output interface mismatch: {outputs}, expected {OUTPUT_BYTES} in this order")


def compile_model(quantized: Any, component_dir: Path) -> Path:
    component_dir.mkdir(parents=True, exist_ok=False)
    try:
        quantized.compile(
            output_path=str(component_dir),
            batch_size=1,
            compress=True,
            log_level=compiler_log_level(),
            tessellate_parameters=None,
            l2_caching_mode=L2CachingMode.NONE,
        )
    except SystemExit as error:
        raise RuntimeError(f"Model Compiler failed to compile {MODEL_ID}") from error
    archives = sorted(component_dir.glob("*_mpk.tar.gz"))
    if len(archives) != 1:
        raise RuntimeError(f"expected exactly one MPK archive, found {len(archives)} in {component_dir}")
    audit_mpk(archives[0])
    print(f"Compiled MPK: {archives[0]}", flush=True)
    return archives[0]


def fidelity_samples(dataset: Path) -> np.ndarray:
    """The preprocessed cal images model.yaml declares for the fidelity comparison."""
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = select_names(dataset, int(selection["seed"]), int(selection["offset"]), int(selection["samples"]))
    return load_images(dataset, names)


def main() -> int:
    arguments = parse_arguments(__doc__, MODEL_DIR)
    (model,) = arguments.models
    precision = str(component_parameters(MODEL_DIR, arguments.build_profile, COMPONENT_ID)["precision"])
    quantized = quantize(model, arguments.build_profile, precision)
    # Before the MLA compile, so a broken quantization shows early.
    samples = fidelity_samples(arguments.fidelity_dataset)
    compared = compare_with_onnx(model, quantized, samples, INPUT, list(OUTPUTS))
    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    write_fidelity_report(MODEL_DIR, arguments.build_profile, compared, arguments.output_dir, reference=REFERENCE)
    compile_model(quantized, arguments.output_dir / COMPONENT_ID)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
