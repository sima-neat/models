#!/usr/bin/env python3
r"""Compile the converted RF-DETR Medium backbone and decoder ONNX into one Modalix MPK each, and measure the quantized
pipeline's fidelity.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the two graphs the conversion wrote (step 4). $calibration is the coco-2017-cal archive
from step 3 (or a directory with at least 55 .jpg, .jpeg or .webp images under cal2017/). Pass it as both datasets:
the build shuffles with seed 42, calibrates on positions 0 to 19 and compares fidelity on positions 50 to 54.

    python models/rf_detr_medium/scripts/compile.py \
        --model build/rf_detr_medium/onnx/backbone.onnx \
        --model build/rf_detr_medium/onnx/decoder.onnx \
        --build-profile w8a16_w16a16 \
        --dataset "$calibration" \
        --fidelity-dataset "$calibration" \
        --output-dir build/rf_detr_medium/w8a16_w16a16

The run writes backbone/rf_detr_medium_w8a16_w16a16_backbone_mpk.tar.gz,
decoder/rf_detr_medium_w8a16_w16a16_decoder_mpk.tar.gz, fidelity.json and compile-outputs.json under --output-dir.
Follow "Prepare a local build for inference" in docs/local-development.md to assemble the package.
w8a8_mixed_w16a16 also calibrates the backbone and marks BF16 regions on a copy via quantize.apply_mixed_precision.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.core.utils import convert_data_generator_to_iterable
from afe.load.importers.general_importer import onnx_source
from calibration import (
    calibration_names,
    fidelity_names,
    load_images,
    prepare_calibration_data,
    select_top_proposals,
    to_afe_layout,
)
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from model_utils.fidelity import write_fidelity_report
from quantize import apply_mixed_precision, backbone_bf16_regions, quantization_config
from sima_utils.data.data_generator import DataGenerator
from surgery import BOUNDARY_SHAPES, FEATURES, GLOBAL_ATTENTION_BLOCKS, INPUT, INPUT_SHAPE, OUTPUTS, PROPOSALS
from utils.compile_helpers import (
    COMPONENT_IDS,
    audit_mpk,
    component_name,
    features_to_nchw,
    fidelity_samples,
    load_backbone_outputs,
    load_reference,
    pipeline_description,
    run_in_subprocess,
    save_backbone_outputs,
    save_outputs,
    save_reference,
    select_graphs,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
# Precisions with BF16 activations. Their layer norms keep FP32 intermediates, as every measured build did.
A16_PRECISIONS = ("w8a16", "w16a16")


def compile_model(
    backbone_source: Path,
    decoder_graph: Path,
    profile_id: str,
    calibration_dataset: Path | None,
    fidelity_dataset: Path,
    output_dir: Path,
) -> dict[str, Path]:
    """Compile the backbone, then the decoder on the backbone's outputs, and return their audited MPKs."""
    parameters = {cid: component_parameters(MODEL_DIR, profile_id, cid) for cid in COMPONENT_IDS}
    bf16_regions = backbone_bf16_regions(profile_id, parameters["backbone"], parameters["decoder"])

    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    calibration = calibration_names(parameters, calibration_dataset, fidelity_dataset, selection)
    evaluation = fidelity_names(fidelity_dataset, selection)

    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    with temporary_build_dir() as build_dir:
        # A mixed build profile compiles a marked copy of the backbone, so the converted file stays as published.
        marked_backbone = build_dir / "graphs" / "backbone.onnx" if bf16_regions else None
        run_in_subprocess(
            prepare_graphs,
            backbone_source=backbone_source,
            decoder_graph=decoder_graph,
            marked_backbone=marked_backbone,
            profile_id=profile_id,
            fidelity_dataset=fidelity_dataset,
            evaluation_names=evaluation,
            build_dir=build_dir,
        )

        graphs, graph_hashes = select_graphs(backbone_source, decoder_graph, marked_backbone, bf16_regions)

        run_in_subprocess(
            compile_backbone,
            graph=graphs["backbone"],
            build_dir=build_dir,
            profile_id=profile_id,
            parameters=parameters,
            calibration_dataset=calibration_dataset,
            calibration_names=calibration,
            fidelity_dataset=fidelity_dataset,
            evaluation_names=evaluation,
        )
        run_in_subprocess(
            compile_decoder,
            graph=graphs["decoder"],
            build_dir=build_dir,
            profile_id=profile_id,
            parameters=parameters["decoder"],
            candidate=pipeline_description(parameters),
        )

        return save_outputs(build_dir, output_dir, profile_id, graph_hashes)


def prepare_graphs(
    backbone_source: Path,
    decoder_graph: Path,
    marked_backbone: Path | None,
    profile_id: str,
    fidelity_dataset: Path,
    evaluation_names: tuple[str, ...],
    build_dir: Path,
) -> None:
    """Save the converted graphs' reference outputs, then mark BF16 regions on a copy of the backbone if mixed."""
    save_reference(backbone_source, decoder_graph, load_images(fidelity_dataset, evaluation_names), build_dir)
    if marked_backbone is None:
        return

    converted = onnx.load(backbone_source)
    backbone = apply_mixed_precision(converted, profile_id)
    if backbone is converted:
        raise RuntimeError(f"{profile_id} declares BF16 regions, but apply_mixed_precision marked none")

    marked_backbone.parent.mkdir()
    onnx.save(backbone, marked_backbone)


def compile_backbone(
    graph: Path,
    build_dir: Path,
    profile_id: str,
    parameters: dict[str, dict[str, Any]],
    calibration_dataset: Path | None,
    calibration_names: tuple[str, ...],
    fidelity_dataset: Path,
    evaluation_names: tuple[str, ...],
) -> None:
    """Compile the backbone and save the outputs of its quantized graph for compile_decoder."""
    backbone_parameters = parameters["backbone"]
    calibration_images = load_images(calibration_dataset, calibration_names) if calibration_names else None

    calibration_inputs = (
        prepare_calibration_data({INPUT: calibration_images}) if "calibration_samples" in backbone_parameters else None
    )
    name = component_name(profile_id, "backbone")
    backbone = quantize_component(graph, name, backbone_parameters, calibration_inputs, {INPUT: tuple(INPUT_SHAPE)})

    if backbone_parameters.get("bf16_regions"):
        require_mixed_precision(backbone, backbone_parameters["bf16_regions"])

    compile_component(backbone, build_dir / name, "backbone", backbone_parameters["precision"])

    evaluation = [execute_backbone(backbone, image) for image in load_images(fidelity_dataset, evaluation_names)]
    # The decoder calibrates on the proposals this quantized backbone selects.
    decoder_calibration = (
        decoder_calibration_inputs(backbone, calibration_images)
        if "calibration_samples" in parameters["decoder"]
        else None
    )
    save_backbone_outputs(build_dir, evaluation, decoder_calibration)


def compile_decoder(
    graph: Path,
    build_dir: Path,
    profile_id: str,
    parameters: dict[str, Any],
    candidate: str,
) -> None:
    """Compile the decoder, then measure the whole pipeline's fidelity and write its report."""
    backbone_outputs = load_backbone_outputs(build_dir)
    reference = load_reference(build_dir)

    calibration_inputs = None
    if "calibration_samples" in parameters:
        calibration_inputs = prepare_calibration_data(
            {FEATURES: backbone_outputs.calibration_features, PROPOSALS: backbone_outputs.calibration_proposals}
        )

    name = component_name(profile_id, "decoder")
    decoder = quantize_component(
        graph,
        name,
        parameters,
        calibration_inputs,
        {tensor: tuple(BOUNDARY_SHAPES[tensor]) for tensor in (FEATURES, PROPOSALS)},
    )
    compile_component(decoder, build_dir / name, "decoder", parameters["precision"])

    compared = []
    for inputs, expected in fidelity_samples(backbone_outputs, reference):
        outputs = decoder.execute(inputs={InputName(tensor): value for tensor, value in inputs.items()}, use_jax=True)
        # Copied, because the compiler may reuse an output's storage on the next execute.
        compared.append(
            {name: (expected[name], np.array(output)) for name, output in zip(OUTPUTS, outputs, strict=True)}
        )

    write_fidelity_report(
        MODEL_DIR,
        profile_id,
        compared,
        build_dir,
        reference="Converted backbone ONNX → CPU TopK/Gather → converted decoder ONNX (ONNX Runtime)",
        candidate=candidate,
    )


def quantize_component(
    graph: Path,
    name: str,
    parameters: dict[str, Any],
    calibration_inputs: dict[str, np.ndarray] | None,
    input_shapes: dict[str, tuple[int, ...]],
) -> Any:
    """Quantize one component. calibration_inputs holds its calibration batches, or None when it does not calibrate."""
    importer = onnx_source(str(graph), shape_dict=input_shapes, layout="NCHW", flexible_batch_size=True)
    loaded = load_model(importer, target=gen2_target)

    calibration_data = None
    if calibration_inputs is not None:
        batches = {InputName(tensor): batch for tensor, batch in calibration_inputs.items()}
        calibration_data = convert_data_generator_to_iterable(DataGenerator(batches))

    return loaded.quantize(
        calibration_data=calibration_data,
        quantization_config=quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )


def require_mixed_precision(quantized: Any, regions: list[str]) -> None:
    """Fail when AFE ignored the BF16 annotations, which would silently build a W8A8 backbone."""
    # The quantized model keeps its network private, and AFE renames every node, so count by operation.
    counts = Counter(
        type(node.ir.operation).__name__
        for node in quantized._net.iter_nodes_recursive()
        if getattr(node.ir, "quant_config", None) is not None
        and node.ir.quant_config.quantization_precision.value == QuantizationPrecision.BFLOAT_16
    )
    logging.info("BF16 backbone operations: %s", dict(sorted(counts.items())))

    # Softmax stays one AFE node, unlike LayerNorm, whose scale and bias AFE splits off.
    softmaxes = GLOBAL_ATTENTION_BLOCKS if "attention_global" in regions else 0
    if not counts or counts["SoftmaxOp"] != softmaxes:
        raise RuntimeError(f"expected BF16 operations including {softmaxes} softmaxes, found {dict(counts)}")


def compile_component(quantized: Any, build_dir: Path, component_id: str, precision: str) -> Path:
    build_dir.mkdir(parents=True, exist_ok=False)
    quantized.compile(
        output_path=str(build_dir),
        log_level=compiler_log_level(),
        # The option applies to every layer norm and INT8 ones reject it, so BF16 regions keep BF16 intermediates.
        layer_norm_use_fp32_intermediates=precision in A16_PRECISIONS,
    )

    archive = find_one_mpk(build_dir)
    audit_mpk(archive, component_id)

    return archive


def execute_backbone(backbone: Any, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the quantized backbone on one image and return its features, scores and boxes."""
    outputs = backbone.execute(inputs={InputName(INPUT): to_afe_layout(image[None])}, use_jax=True)
    # Copied, because the compiler may reuse an output's storage on the next execute.
    features, scores, boxes = (np.array(output) for output in outputs)

    return features_to_nchw(features), scores, boxes


def decoder_calibration_inputs(backbone: Any, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the features and top proposals the quantized backbone produces for each calibration image."""
    features, proposals = [], []
    for image in images:
        image_features, scores, boxes = execute_backbone(backbone, image)
        features.append(image_features[0].astype(np.float32))
        proposals.append(select_top_proposals(scores, boxes)[0])

    return np.stack(features), np.stack(proposals)


def main() -> int:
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

    for component_id, archive in archives.items():
        print(f"Compiled {component_id} MPK: {archive}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
