#!/usr/bin/env python3
"""Compile the RT-DETRv2 R50vd backbone and decoder into Modalix MPKs and measure numerical fidelity.

See docs/getting-started.md for environment setup and compile commands, and "Prepare a local build for inference" in
docs/local-development.md to assemble the package.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from afe.apis.defines import InputName
from afe.apis.loaded_net import load_model
from afe.load.importers.general_importer import onnx_source
from calibration import channels_last, decoder_inputs, load_images, select_images
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    run_in_subprocess,
    temporary_build_dir,
)
from model_utils.fidelity import write_fidelity_report
from model_utils.onnx_graph import open_session
from quantize import quantization_config
from surgery import BACKBONE_OUTPUTS, DECODER_INPUTS, MODEL_ID, OUTPUTS
from utils.compile_helpers import (
    COMPONENTS,
    OUTPUT_SHAPES,
    audit_mpk,
    fidelity_samples,
    save_outputs,
    save_samples,
)

MODEL_DIR = Path(__file__).resolve().parents[1]


def compile_model(backbone_graph, decoder_graph, profile, fidelity_dataset, output_dir):
    """Compile each component in a separate process to release memory before compiling the next one."""
    parameters = {name: component_parameters(MODEL_DIR, profile, name) for name in COMPONENTS}
    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    evaluation_names = select_images(fidelity_dataset, selection["seed"], selection["offset"], selection["samples"])

    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    with temporary_build_dir() as work:
        run_in_subprocess(
            save_reference_outputs,
            backbone_graph=backbone_graph,
            decoder_graph=decoder_graph,
            dataset=fidelity_dataset,
            evaluation_names=evaluation_names,
            work=work,
        )
        run_in_subprocess(
            compile_backbone,
            graph=backbone_graph,
            profile=profile,
            parameters=parameters["backbone"],
            dataset=fidelity_dataset,
            evaluation_names=evaluation_names,
            work=work,
        )
        run_in_subprocess(
            compile_decoder, graph=decoder_graph, profile=profile, parameters=parameters["decoder"], work=work
        )

        return save_outputs(work, output_dir, profile, (backbone_graph, decoder_graph))


def save_reference_outputs(backbone_graph, decoder_graph, dataset, evaluation_names, work):
    """Run the converted FP32 pipeline on the fidelity images, the reference for the compiled one."""
    backbone = open_session(backbone_graph, inter_op_num_threads=1)
    decoder = open_session(decoder_graph, inter_op_num_threads=1)

    def reference_predictions():
        for image in load_images(dataset, evaluation_names):
            heads = backbone.run(None, {"input": image[None]})
            yield decoder.run(None, decoder_feed(heads))

    save_samples(work / "reference.npz", OUTPUTS, reference_predictions())


def compile_backbone(graph, profile, parameters, dataset, evaluation_names, work):
    """Save the quantized backbone outputs so the decoder can use them for the fidelity check."""
    model = quantize_component(graph, f"{MODEL_ID}_{profile}_backbone", parameters)

    outputs = (execute_backbone(model, image) for image in load_images(dataset, evaluation_names))
    save_samples(work / "backbone-evaluation.npz", BACKBONE_OUTPUTS, outputs)
    compile_component(model, work, "backbone")


def compile_decoder(graph, profile, parameters, work):
    """Check the decoder on the quantized backbone's top 300 proposals."""
    model = quantize_component(graph, f"{MODEL_ID}_{profile}_decoder", parameters)
    compile_component(model, work, "decoder")

    compared = []
    for heads, expected in fidelity_samples(work):
        inputs = {InputName(name): value for name, value in decoder_feed(heads).items()}
        actual = model.execute(inputs=inputs, use_jax=True)
        compared.append(
            {name: (target, np.array(value)) for name, target, value in zip(OUTPUTS, expected, actual, strict=True)}
        )

    write_fidelity_report(
        MODEL_DIR,
        profile,
        compared,
        work,
        reference="Converted backbone ONNX -> CPU Top300/Gather -> converted decoder ONNX (ONNX Runtime)",
        candidate=f"AFE profile {profile}: backbone -> CPU Top300/Gather -> bounded-reference decoder (JAX execute)",
    )


def quantize_component(graph, name, parameters):
    """Quantize one BF16 component, which takes no calibration data."""
    loaded = load_model(onnx_source(str(graph), layout="NCHW"))
    return loaded.quantize(
        calibration_data=None,
        quantization_config=quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )


def compile_component(model, root, component):
    output = root / component
    output.mkdir()
    model.compile(output_path=str(output), log_level=compiler_log_level())
    audit_mpk(find_one_mpk(output), component)


def execute_backbone(model, image):
    tensors = tuple(
        np.asarray(v) for v in model.execute(inputs={InputName("input"): channels_last(image[None])}, use_jax=True)
    )
    if len(tensors) != 4 or any(
        v.shape != shape or v.dtype != np.float32 or not np.isfinite(v).all()
        for v, shape in zip(tensors, OUTPUT_SHAPES["backbone"], strict=True)
    ):
        raise ValueError("Unexpected quantized backbone outputs")
    return tensors


def decoder_feed(outputs):
    return {
        name: np.ascontiguousarray(value) for name, value in zip(DECODER_INPUTS, decoder_inputs(outputs), strict=True)
    }


def main():
    arguments = parse_arguments(__doc__, MODEL_DIR)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    backbone_graph, decoder_graph = arguments.models
    archives = compile_model(
        backbone_graph, decoder_graph, arguments.build_profile, arguments.fidelity_dataset, arguments.output_dir
    )

    for component, archive in archives.items():
        print(f"Compiled {component} MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
