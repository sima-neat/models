#!/usr/bin/env python3
r"""Compile the converted RF-DETR Seg Medium backbone and decoder ONNX into one Modalix MPK each, and measure the
quantized pipeline's fidelity.

Run it from the repository root in a Model Compiler environment with this checkout's tools installed (step 5 of
docs/getting-started.md), on the two graphs the conversion wrote (step 4). $calibration is the coco-2017-cal archive
that step 3 fetches, or a directory. The build draws from its .jpg, .jpeg and .webp images under cal2017/, at any
depth, or from all of them when it has no cal2017/, and needs at least 55 of those. Pass it as both datasets: the
build shuffles those image names with seed 42, calibrates on positions 0 to 19 and compares fidelity on positions 50
to 54, and stops if the two paths differ.

    python models/rf_detr_seg_medium/scripts/compile.py \
        --model build/rf_detr_seg_medium/onnx/backbone.onnx \
        --model build/rf_detr_seg_medium/onnx/decoder.onnx \
        --build-profile w8a16_w16a16 \
        --dataset "$calibration" \
        --fidelity-dataset "$calibration" \
        --output-dir build/rf_detr_seg_medium/w8a16_w16a16

Each phase runs in its own process. The W8A16 backbone compiles without calibration, then runs the 20 calibration
images; the decoder calibrates on its features and the top 200 proposals the host selects from them. The run writes,
under build/rf_detr_seg_medium/w8a16_w16a16:

    backbone/rf_detr_seg_medium_w8a16_w16a16_backbone_mpk.tar.gz
    decoder/rf_detr_seg_medium_w8a16_w16a16_decoder_mpk.tar.gz
    fidelity.json
    compile-outputs.json

Prepare a local build for inference in docs/local-development.md lays these files out as the package inference.py reads,
and the benchmarks take each MPK as an --mpk. w8a16_w8a8_mixed instead compiles a W8A8 decoder from a copy with BF16
regions marked by quantize.apply_mixed_precision.
"""

from __future__ import annotations

import logging
import math
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from afe.apis.defines import InputName, gen2_target
from afe.apis.loaded_net import load_model
from afe.core.configs import QuantizationPrecision
from afe.load.importers.general_importer import onnx_source
from calibration import (
    calibration_names,
    fidelity_names,
    load_images,
    prepare_calibration_data,
    select_top_proposals,
    to_afe_layout,
)
from model_registry.fetch import sha256_file
from model_registry.model import load_model as load_metadata
from model_utils.compile import (
    audit_single_mla_mpk,
    compiler_log_level,
    component_parameters,
    find_one_mpk,
    parse_arguments,
    temporary_build_dir,
)
from model_utils.fidelity import write_fidelity_report
from quantize import DECODER_SOFTMAXES, apply_mixed_precision, component_bf16_regions, quantization_config
from surgery import (
    BOUNDARY_SHAPES,
    BOXES,
    FEATURES,
    GLOBAL_ATTENTION_BLOCKS,
    INPUT,
    INPUT_SHAPE,
    OUTPUT_SHAPES,
    OUTPUTS,
    PROPOSALS,
    SCORES,
)
from utils.compile_helpers import (
    BackboneOutputs,
    copy_component_archives,
    features_to_nchw,
    measure_fidelity,
    pipeline_description,
    reference_outputs,
    run_phase,
    write_compile_outputs,
)

MODEL_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "rf_detr_seg_medium"
# Precisions with BF16 activations. Their layer norms keep FP32 intermediates, as every measured build did.
A16_PRECISIONS = ("w8a16", "w16a16")
COMPONENT_IDS = ("backbone", "decoder")
# Files the compilation phases pass to each other in the temporary directory.
REFERENCE_OUTPUTS = "reference_outputs.npz"
BACKBONE_OUTPUTS = "backbone_outputs.npz"
FIDELITY_REPORT = "fidelity.json"


def _float32_bytes(shape: list[int]) -> int:
    return math.prod(shape) * 4


# The one-MLA audit's contract for each component. MPK manifests record each public tensor's size in bytes.
COMPONENT_INTERFACES = {
    "backbone": {
        "input_bytes": {INPUT: _float32_bytes(INPUT_SHAPE)},
        "output_bytes": [_float32_bytes(BOUNDARY_SHAPES[name]) for name in (FEATURES, SCORES, BOXES)],
        "output_kernel": "pass_through",
    },
    "decoder": {
        "input_bytes": {name: _float32_bytes(BOUNDARY_SHAPES[name]) for name in (FEATURES, PROPOSALS)},
        "output_bytes": [_float32_bytes(OUTPUT_SHAPES[name]) for name in OUTPUTS],
        "output_kernel": "pass_through",
    },
}


def compile_model(
    backbone_source: Path,
    decoder_source: Path,
    profile_id: str,
    calibration_dataset: Path | None,
    fidelity_dataset: Path,
    output_dir: Path,
) -> dict[str, Path]:
    """Compile the backbone, then the decoder on the backbone's outputs, and return their audited MPKs."""
    parameters = {
        component_id: component_parameters(MODEL_DIR, profile_id, component_id) for component_id in COMPONENT_IDS
    }
    bf16_regions = component_bf16_regions(profile_id, parameters)

    selection = load_metadata(MODEL_DIR)["numerical_fidelity"]["selection"]
    calibration = calibration_names(parameters, calibration_dataset, fidelity_dataset, selection)
    evaluation = fidelity_names(fidelity_dataset, selection)

    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    with temporary_build_dir() as build_dir:
        # A mixed build profile compiles a marked copy of each component it marks, so the converted files stay as
        # published.
        marked_graphs = {
            component_id: build_dir / "graphs" / f"{component_id}.onnx"
            for component_id in COMPONENT_IDS
            if bf16_regions[component_id]
        }
        run_phase(
            "RF-DETR graph preparation",
            _prepare_phase,
            backbone_source=backbone_source,
            decoder_source=decoder_source,
            marked_graphs=marked_graphs,
            profile_id=profile_id,
            fidelity_dataset=fidelity_dataset,
            evaluation_names=evaluation,
            build_dir=build_dir,
        )
        for component_id, graph in marked_graphs.items():
            if not graph.is_file():
                raise RuntimeError(
                    f"graph preparation wrote no marked {component_id} for {bf16_regions[component_id]}: {graph}"
                )

        backbone_graph = marked_graphs.get("backbone", backbone_source)
        decoder_graph = marked_graphs.get("decoder", decoder_source)
        graph_hashes = {
            "backbone": sha256_file(backbone_graph)[0],
            "decoder": sha256_file(decoder_graph)[0],
        }

        run_phase(
            "RF-DETR backbone compilation",
            _backbone_phase,
            graph=backbone_graph,
            build_dir=build_dir,
            profile_id=profile_id,
            parameters=parameters,
            calibration_dataset=calibration_dataset,
            calibration_names=calibration,
            fidelity_dataset=fidelity_dataset,
            evaluation_names=evaluation,
        )

        run_phase(
            "RF-DETR decoder compilation and fidelity",
            _decoder_phase,
            graph=decoder_graph,
            build_dir=build_dir,
            profile_id=profile_id,
            parameters=parameters["decoder"],
            candidate=pipeline_description(parameters),
        )

        built = {
            component_id: find_one_mpk(build_dir / _component_name(profile_id, component_id))
            for component_id in COMPONENT_IDS
        }
        output_dir.mkdir(parents=True)
        archives = copy_component_archives(built, output_dir)
        shutil.copyfile(build_dir / FIDELITY_REPORT, output_dir / FIDELITY_REPORT)
        write_compile_outputs(output_dir, MODEL_ID, profile_id, archives, graph_hashes)

    return archives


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


def _prepare_phase(
    backbone_source: Path,
    decoder_source: Path,
    marked_graphs: dict[str, Path],
    profile_id: str,
    fidelity_dataset: Path,
    evaluation_names: tuple[str, ...],
    build_dir: Path,
) -> None:
    """Save the converted graphs' outputs on the fidelity images as the reference.

    Then, for each component a mixed build profile marks, which marked_graphs names, save the component with its BF16
    regions marked there. ONNX Runtime cannot run the marks, so the reference comes from the converted graphs.
    """
    images = load_images(fidelity_dataset, evaluation_names)
    np.savez(build_dir / REFERENCE_OUTPUTS, **reference_outputs(backbone_source, decoder_source, images))

    sources = {"backbone": backbone_source, "decoder": decoder_source}
    for component_id, marked_graph in marked_graphs.items():
        converted = onnx.load(sources[component_id])
        graph = apply_mixed_precision(converted, profile_id, component_id)
        if graph is converted:
            raise RuntimeError(
                f"{profile_id} declares {component_id} BF16 regions, but apply_mixed_precision marked none"
            )

        marked_graph.parent.mkdir(exist_ok=True)
        onnx.save(graph, marked_graph)


def _backbone_phase(
    graph: Path,
    build_dir: Path,
    profile_id: str,
    parameters: dict[str, dict[str, Any]],
    calibration_dataset: Path | None,
    calibration_names: tuple[str, ...],
    fidelity_dataset: Path,
    evaluation_names: tuple[str, ...],
) -> None:
    """Compile the backbone and save its outputs for the decoder phase."""
    backbone_parameters = parameters["backbone"]
    calibration_images = load_images(calibration_dataset, calibration_names) if calibration_names else None

    calibration_data = None
    if "calibration_samples" in backbone_parameters:
        calibration_data = prepare_calibration_data({INPUT: calibration_images})

    name = _component_name(profile_id, "backbone")
    backbone = _quantize_component(
        graph,
        name,
        backbone_parameters,
        calibration_data,
        {INPUT: tuple(INPUT_SHAPE)},
    )

    if backbone_parameters.get("bf16_regions"):
        _require_bf16_regions(backbone, "backbone", backbone_parameters["bf16_regions"])

    _compile_component(backbone, build_dir / name, "backbone", backbone_parameters["precision"])

    features, scores, boxes = zip(
        *(_execute_backbone(backbone, image) for image in load_images(fidelity_dataset, evaluation_names)),
        strict=True,
    )
    outputs = BackboneOutputs(np.concatenate(features), np.concatenate(scores), np.concatenate(boxes))

    if "calibration_samples" in parameters["decoder"]:
        # The decoder calibrates on the proposals this quantized backbone selects.
        outputs.calibration_features, outputs.calibration_proposals = _decoder_calibration_inputs(
            backbone, calibration_images
        )

    outputs.save(build_dir / BACKBONE_OUTPUTS)


def _decoder_phase(
    graph: Path,
    build_dir: Path,
    profile_id: str,
    parameters: dict[str, Any],
    candidate: str,
) -> None:
    """Compile the decoder, then measure the whole pipeline's fidelity and write its report."""
    backbone_outputs = BackboneOutputs.load(build_dir / BACKBONE_OUTPUTS)
    with np.load(build_dir / REFERENCE_OUTPUTS) as saved:
        reference = dict(saved)

    calibration_data = None
    if "calibration_samples" in parameters:
        calibration_data = prepare_calibration_data(
            {
                FEATURES: backbone_outputs.calibration_features,
                PROPOSALS: backbone_outputs.calibration_proposals,
            }
        )

    name = _component_name(profile_id, "decoder")
    decoder = _quantize_component(
        graph,
        name,
        parameters,
        calibration_data,
        {tensor: tuple(BOUNDARY_SHAPES[tensor]) for tensor in (FEATURES, PROPOSALS)},
    )

    if parameters.get("bf16_regions"):
        _require_bf16_regions(decoder, "decoder", parameters["bf16_regions"])

    _compile_component(decoder, build_dir / name, "decoder", parameters["precision"])

    compared = measure_fidelity(decoder, backbone_outputs, reference)
    write_fidelity_report(
        MODEL_DIR,
        profile_id,
        compared,
        build_dir,
        reference="Converted backbone ONNX → CPU TopK/Gather → converted decoder ONNX (ONNX Runtime)",
        candidate=candidate,
    )


def _component_name(profile_id: str, component_id: str) -> str:
    """Name a component's quantized model and its build directory."""
    return f"{MODEL_ID}_{profile_id}_{component_id}"


def _quantize_component(
    graph: Path,
    name: str,
    parameters: dict[str, Any],
    calibration_data: Any,
    input_shapes: dict[str, tuple[int, ...]],
) -> Any:
    importer = onnx_source(str(graph), shape_dict=input_shapes, layout="NCHW", flexible_batch_size=True)
    loaded = load_model(importer, target=gen2_target)

    return loaded.quantize(
        calibration_data=calibration_data,
        quantization_config=quantization_config(parameters),
        model_name=name,
        log_level=compiler_log_level(),
    )


def _require_bf16_regions(quantized: Any, component_id: str, regions: list[str]) -> None:
    """Fail when AFE ignored the BF16 annotations, which would silently build a W8A8 component."""
    # The quantized model keeps its network private, and AFE renames every node, so count by operation.
    counts = Counter(
        type(node.ir.operation).__name__
        for node in quantized._net.iter_nodes_recursive()
        if getattr(node.ir, "quant_config", None) is not None
        and node.ir.quant_config.quantization_precision.value == QuantizationPrecision.BFLOAT_16
    )
    logging.info("BF16 %s operations: %s", component_id, dict(sorted(counts.items())))

    # Softmax stays one AFE node, unlike LayerNorm, whose scale and bias AFE splits off.
    region_softmaxes = {"attention_global": GLOBAL_ATTENTION_BLOCKS, "transformer": DECODER_SOFTMAXES}
    softmaxes = sum(region_softmaxes.get(region, 0) for region in regions)
    if not counts or counts["SoftmaxOp"] != softmaxes:
        raise RuntimeError(f"expected BF16 operations including {softmaxes} softmaxes, found {dict(counts)}")


def _compile_component(
    quantized: Any,
    build_dir: Path,
    component_id: str,
    precision: str,
) -> Path:
    build_dir.mkdir(parents=True, exist_ok=False)
    quantized.compile(
        output_path=str(build_dir),
        log_level=compiler_log_level(),
        # The option applies to every layer norm and INT8 ones reject it, so BF16 regions keep BF16 intermediates.
        layer_norm_use_fp32_intermediates=precision in A16_PRECISIONS,
    )

    archive = find_one_mpk(build_dir)
    audit_single_mla_mpk(archive, **COMPONENT_INTERFACES[component_id])

    return archive


def _execute_backbone(backbone: Any, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the quantized backbone on one image and return its features, scores and boxes."""
    outputs = backbone.execute(inputs={InputName(INPUT): to_afe_layout(image[None])}, use_jax=True)
    features, scores, boxes = (np.asarray(output) for output in outputs)

    return features_to_nchw(features), scores, boxes


def _decoder_calibration_inputs(backbone: Any, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the features and top proposals the quantized backbone produces for each calibration image."""
    features = []
    proposals = []

    for image in images:
        image_features, scores, boxes = _execute_backbone(backbone, image)
        features.append(image_features[0].astype(np.float32))
        proposals.append(select_top_proposals(scores, boxes)[0])

    return np.stack(features), np.stack(proposals)


if __name__ == "__main__":
    raise SystemExit(main())
