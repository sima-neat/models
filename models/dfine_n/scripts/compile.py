#!/usr/bin/env python3
r"""Compile the D-FINE Nano backbone and decoder and compare their predictions with the converted ONNX graphs.

In the Model Compiler environment, install the repository tools as shown in step 5 of docs/getting-started.md.
Use the COCO calibration archive or directory from step 3 for both datasets. The mixed profile uses the first
20 images of a seeded shuffle for calibration and images 51–55 for the comparison.

    python models/dfine_n/scripts/compile.py \
        --model build/dfine_n/onnx/backbone.onnx \
        --model build/dfine_n/onnx/decoder.onnx \
        --build-profile w8a8_mixed_w16a16 \
        --dataset "$calibration" \
        --fidelity-dataset "$calibration" \
        --output-dir build/dfine_n/w8a8_mixed_w16a16

For w16a16, omit --dataset. Neither component needs calibration in that profile.

The output directory contains an MPK in each of backbone/ and decoder/, compile-outputs.json and fidelity.json.
Follow "Prepare a local build for inference" in docs/local-development.md to assemble the package. Quantization can
reorder the top 300 proposals, so use COCO accuracy to judge the model and fidelity to investigate differences.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from afe.apis.defines import InputName
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import (
    calibration_names,
    channels_last,
    decoder_inputs,
    load_images,
    prepare_calibration_data,
    select_images,
)
from model_registry.model import load_model as load_metadata
from model_utils.compile import compiler_log_level, find_one_mpk, parse_arguments, temporary_build_dir
from model_utils.fidelity import write_fidelity_report
from quantize import apply_mixed_precision, calibrates, profile_parameters, quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import BACKBONE_OUTPUTS, DECODER_INPUTS, MODEL_ID, OUTPUTS
from utils.compile_helpers import (
    OUTPUT_SHAPES,
    audit_mpk,
    fidelity_samples,
    run_in_subprocess,
    save_outputs,
    save_samples,
    session,
)

MODEL_DIR = Path(__file__).resolve().parents[1]


def compile_model(backbone_source, decoder_graph, profile, dataset, fidelity_dataset, output_dir):
    """Compile each component in a separate process to release memory before compiling the next one."""
    metadata = load_metadata(MODEL_DIR)
    parameters = profile_parameters(metadata, profile)
    selection = metadata["numerical_fidelity"]["selection"]
    calibration_images = calibration_names(parameters, dataset, fidelity_dataset, selection)
    evaluation_names = select_images(fidelity_dataset, selection["seed"], selection["offset"], selection["samples"])

    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    with temporary_build_dir() as work:
        # Keep the original backbone for the FP32 comparison.
        backbone_graph = (
            work / "graphs" / "backbone.onnx" if "bf16_regions" in parameters["backbone"] else backbone_source
        )
        run_in_subprocess(
            prepare_graphs,
            backbone_source=backbone_source,
            decoder_graph=decoder_graph,
            backbone_graph=backbone_graph,
            dataset=fidelity_dataset,
            evaluation_names=evaluation_names,
            work=work,
            profile=profile,
            parameters=parameters["backbone"],
        )
        if backbone_graph != backbone_source and not backbone_graph.is_file():
            raise RuntimeError("graph preparation wrote no marked backbone")

        run_in_subprocess(
            compile_backbone,
            graph=backbone_graph,
            profile=profile,
            parameters=parameters["backbone"],
            dataset=fidelity_dataset,
            calibration_images=calibration_images,
            evaluation_names=evaluation_names,
            work=work,
        )
        run_in_subprocess(
            compile_decoder, graph=decoder_graph, profile=profile, parameters=parameters["decoder"], work=work
        )

        return save_outputs(work, output_dir, profile, (backbone_graph, decoder_graph))


def prepare_graphs(
    backbone_source, decoder_graph, backbone_graph, dataset, evaluation_names, work, profile, parameters
):
    """Run the original ONNX pipeline before marking BF16 regions on a copy of the backbone."""
    backbone = session(backbone_source)
    decoder = session(decoder_graph)

    def reference_predictions():
        for image in load_images(dataset, evaluation_names):
            heads = backbone.run(None, {"input": image[None]})
            yield decoder.run(None, decoder_feed(heads))

    save_samples(work / "reference.npz", OUTPUTS, reference_predictions())

    if "bf16_regions" in parameters:
        source = onnx.load(backbone_source)
        marked = apply_mixed_precision(source, profile)
        if marked is source:
            raise RuntimeError(f"apply_mixed_precision marked none of the {profile} backbone")
        backbone_graph.parent.mkdir()
        onnx.save(marked, backbone_graph)


def compile_backbone(graph, profile, parameters, dataset, calibration_images, evaluation_names, work):
    """Save the quantized backbone outputs so the decoder can use them for the fidelity check."""
    data = None
    if calibrates(parameters):
        images = prepare_calibration_data(dataset, calibration_images)
        data = convert_data_generator_to_iterable(DataGenerator({InputName("input"): images}))

    model = quantize_component(graph, f"{MODEL_ID}_{profile}_backbone", parameters, data)

    outputs = (execute_backbone(model, image) for image in load_images(dataset, evaluation_names))
    save_samples(work / "backbone-evaluation.npz", BACKBONE_OUTPUTS, outputs)
    compile_component(model, work, "backbone")


def compile_decoder(graph, profile, parameters, work):
    """The W16A16 decoder needs no calibration. Check it on the quantized backbone's top 300 proposals."""
    model = quantize_component(graph, f"{MODEL_ID}_{profile}_decoder", parameters, None)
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


def quantize_component(graph, name, parameters, data):
    """Quantize one component; data is its calibration stream, or None when it skips calibration."""
    loaded = load_model(onnx_source(str(graph), layout="NCHW"))
    quantized = loaded.quantize(
        calibration_data=data,
        quantization_config=quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )
    if "bf16_regions" in parameters:
        require_mixed_precision(quantized)
    return quantized


def require_mixed_precision(quantized):
    """Require INT8 and BF16 convolutions in the backbone, so its marked regions reached the quantized model.

    Only fused convolutions count. An INT8 input adapter says nothing about the arithmetic.
    """
    counts = Counter(
        node.ir.quant_config.quantization_precision.value
        for node in quantized._net.iter_nodes_recursive()
        if type(getattr(node.ir, "operation", None)).__name__ == "ConvAddActivationOp"
        and getattr(node.ir, "quant_config", None) is not None
    )
    logging.info("Mixed backbone convolution precisions: %s", dict(counts))
    if not counts[QuantizationPrecision.BFLOAT_16] or not counts[QuantizationPrecision.INT_8]:
        raise RuntimeError(f"Expected BF16 and INT8 convolutions in the mixed backbone, found {dict(counts)}")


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
        backbone_graph,
        decoder_graph,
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
