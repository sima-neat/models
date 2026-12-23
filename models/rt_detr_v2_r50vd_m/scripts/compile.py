#!/usr/bin/env python3
"""Compile the RT-DETRv2 R50vd-m backbone and decoder into Modalix MPKs and measure numerical fidelity.

See docs/getting-started.md for environment setup and compile commands, and "Prepare a local build for inference" in
docs/local-development.md to assemble the package.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import onnx
from afe.apis.defines import InputName
from afe.apis.loaded_net import load_model
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import load_images, select_images, select_queries
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    audit_float32_single_mla_mpk,
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    run_in_subprocess,
    temporary_build_dir,
)
from model_utils.fidelity import write_fidelity_report
from model_utils.onnx_graph import open_session
from quantize import apply_mixed_precision, quantization_config, require_mixed_precision
from sima_utils.data.data_generator import DataGenerator
from surgery import BACKBONE_OUTPUTS, DECODER_INPUTS, DECODER_OUTPUTS, INPUT_SHAPE, MODEL_ID
from utils.compile_helpers import COMPONENTS, channels_last, compared_outputs, save_outputs, save_samples

MODEL_DIR = Path(__file__).resolve().parents[1]
INPUTS = {"backbone": {"input": INPUT_SHAPE}, "decoder": DECODER_INPUTS}
OUTPUTS = {"backbone": BACKBONE_OUTPUTS, "decoder": DECODER_OUTPUTS}


def compile_model(graphs, profile, dataset, fidelity_dataset, output_dir):
    """Compile each component in a separate process to release memory before compiling the next one."""
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    parameters = [component_parameters(MODEL_DIR, profile, component) for component in COMPONENTS]
    if dataset is None and any("calibration_samples" in values for values in parameters):
        raise ValueError(f"build profile {profile} calibrates, so it needs --dataset")

    with temporary_build_dir() as work:
        run_in_subprocess(save_reference, graphs=graphs, dataset=fidelity_dataset, work=work)
        for component, graph in zip(COMPONENTS, graphs, strict=True):
            run_in_subprocess(
                compile_component, component=component, graph=graph, profile=profile, dataset=dataset, work=work
            )

        write_fidelity_report(
            MODEL_DIR,
            profile,
            compared_outputs(work),
            work,
            reference="Converted ONNX graphs (ONNX Runtime)",
            candidate=f"AFE profile {profile}: each component on the ONNX pipeline's inputs to it (JAX execute)",
        )

        return save_outputs(work, output_dir, profile, graphs)


def save_reference(graphs, dataset, work):
    """Run the converted FP32 pipeline on the fidelity images and keep every component's inputs and outputs."""
    backbone, decoder = (open_session(graph, inter_op_num_threads=1) for graph in graphs)
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    names = select_images(dataset, selection["seed"], selection["offset"], selection["samples"])
    images = load_images(dataset, names)

    proposals = [backbone.run(None, {"input": image[None]}) for image in images]
    queries = [select_queries(outputs) for outputs in proposals]
    predictions = [decoder.run(None, dict(zip(DECODER_INPUTS, inputs, strict=True))) for inputs in queries]

    save_samples(work / "backbone-inputs.npz", INPUTS["backbone"], [(image[None],) for image in images])
    save_samples(work / "backbone-reference.npz", BACKBONE_OUTPUTS, proposals)
    save_samples(work / "decoder-inputs.npz", DECODER_INPUTS, queries)
    save_samples(work / "decoder-reference.npz", DECODER_OUTPUTS, predictions)


def compile_component(component, graph, profile, dataset, work):
    """Quantize one component, execute it on the reference inputs, and compile and audit its MPK."""
    parameters = component_parameters(MODEL_DIR, profile, component)
    output = work / component
    output.mkdir()

    mixed = "bf16_regions" in parameters
    if mixed:
        marked = output / "marked.onnx"
        onnx.save(apply_mixed_precision(onnx.load(graph), profile), marked)
        graph = marked

    calibration_data = None
    if "calibration_samples" in parameters:
        names = select_images(
            dataset,
            load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]["seed"],
            0,
            int(parameters["calibration_samples"]),
        )
        images = channels_last(load_images(dataset, names))
        calibration_data = convert_data_generator_to_iterable(DataGenerator({InputName("input"): images}))

    quantized = load_model(onnx_source(str(graph), layout="NCHW")).quantize(
        calibration_data=calibration_data,
        quantization_config=quantization_config(parameters),
        model_name=f"{MODEL_ID}_{profile}_{component}",
        log_level=compiler_log_level(),
    )
    if mixed:
        require_mixed_precision(quantized, parameters["bf16_regions"])

    with np.load(work / f"{component}-inputs.npz", allow_pickle=False) as samples:
        inputs = {InputName(name): channels_last(samples[name]) for name in INPUTS[component]}
    count = len(next(iter(inputs.values())))
    executed = (
        quantized.execute(inputs={name: value[index : index + 1] for name, value in inputs.items()}, use_jax=True)
        for index in range(count)
    )
    save_samples(work / f"{component}-quantized.npz", OUTPUTS[component], executed)

    quantized.compile(output_path=str(output / "mpk"), log_level=compiler_log_level())
    audit_float32_single_mla_mpk(find_one_mpk(output / "mpk"), INPUTS[component], list(OUTPUTS[component].values()))


def main():
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    archives = compile_model(
        arguments.models,
        arguments.build_profile,
        arguments.dataset,
        arguments.fidelity_dataset,
        arguments.output_dir,
    )

    for component, archive in archives.items():
        print(f"Compiled {component} MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
