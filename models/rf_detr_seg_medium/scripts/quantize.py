"""How RF-DETR Seg Medium is quantized: the Model Compiler configuration for each component's precision, and the BF16
regions a mixed build profile marks in an otherwise INT8 backbone or decoder.

compile.py imports quantization_config for each component, and component_bf16_regions, apply_mixed_precision and
require_mixed_precision for the components a profile marks; no other stage imports this module. It loads without the
Model Compiler, so the build tests read it on a host.

w8a16_w8a8_mixed keeps the decoder's transformer, which computes the boxes and class logits, and its outputs in BF16
and runs the mask head and mask product INT8. It scored 0.4444 COCO val2017 mask mAP at 32.1 FPS, against
w8a16_w16a16's 0.4516 at 12.1 FPS (tests/tests.yaml). The backbone regions serve the w8a8_mixed_w16a16 recipe
that model.yaml keeps commented out.
"""

from __future__ import annotations

import copy
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from surgery import (
    BACKBONE_BLOCKS,
    BOXES,
    DECODER_LAYERS,
    FEATURES,
    GLOBAL_ATTENTION_BLOCKS,
    SCORES,
)
from utils.compile_helpers import backbone_blocks, insert_precision_hints, precision_marks, readers, upstream_nodes
from utils.surgery_helpers import index_graph, require

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_IDS = ("backbone", "decoder")
# Backbone regions a mixed build profile can run BF16 in an otherwise INT8 backbone.
BACKBONE_BF16_REGIONS = ("residual", "attention_global", "projector", "head", "outputs")
# The decoder's transformer computes the boxes and class logits, while the mask head and mask product that only
# the masks need stay INT8.
DECODER_BF16_REGIONS = ("transformer", "outputs")
COMPONENT_BF16_REGIONS = {"backbone": BACKBONE_BF16_REGIONS, "decoder": DECODER_BF16_REGIONS}
# Each decoder layer has a self-attention softmax and a deformable-attention weight softmax.
DECODER_SOFTMAXES = 2 * DECODER_LAYERS
FEATURE_TAPS = 4
# Operations that only move values. AFE gives most of them the precision their inputs share, but runs a Concat INT8.
LAYOUT_OPS = {"Reshape", "Transpose", "Slice", "Split", "Concat", "Tile"}


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for a component's precision."""
    from afe.apis.defines import (
        BiasCorrectionType,
        HistogramMSEMethod,
        QuantizationParams,
        SkipCalibration,
        bfloat16_scheme,
        quantization_scheme,
    )

    precision = parameters["precision"]
    calibrates = "calibration_samples" in parameters
    # BF16 activations need no calibrated ranges, except where AFE keeps an operator in INT8: it has no
    # BF16 Sin or Cos and runs them as INT8 lookup tables. The decoder's query sine embedding is such a
    # Sin, so the decoder calibrates even at W16A16, while a W8A16 backbone skips calibration.
    calibration = HistogramMSEMethod(int(parameters["calibration_bins"])) if calibrates else SkipCalibration()

    if parameters.get("per_token") and precision != "w8a16":
        raise ValueError("only a W8A16 component can declare per_token")

    if precision == "w8a8":
        if not calibrates:
            raise ValueError("a W8A8 component must declare calibration_bins and calibration_samples")

        return QuantizationParams(
            calibration_method=calibration,
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Bias correction measured +0.1 COCO mAP on the RF-DETR Small INT8 backbone.
            biascorr_type=BiasCorrectionType.REGULAR,
        )

    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=calibration,
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=bool(parameters.get("per_token", False)),
        )

    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=calibration,
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )

    raise ValueError(f"unsupported precision: {precision}")


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str, component_id: str) -> onnx.ModelProto:
    """Return the component graph a build profile compiles: a copy with its declared BF16 regions marked, or the
    converted graph unchanged when the profile declares none for the component."""
    parameters = {component: component_parameters(MODEL_DIR, profile_id, component) for component in COMPONENT_IDS}
    regions = component_bf16_regions(profile_id, parameters)[component_id]
    if not regions:
        return model

    marked = copy.deepcopy(model)
    find_regions = {"backbone": _backbone_region_operations, "decoder": _decoder_region_operations}[component_id]
    marks = precision_marks(marked, _promoted(find_regions(marked), regions), LAYOUT_OPS)
    insert_precision_hints(marked, marks)
    onnx.checker.check_model(marked)

    bf16_marks = list(marks.values()).count("bfloat16")
    int8_marks = list(marks.values()).count("int8")
    logging.info("Marked %d %s operations BF16 and %d INT8 for %s", bf16_marks, component_id, int8_marks, regions)

    return marked


def require_mixed_precision(quantized: Any, component_id: str, regions: list[str]) -> None:
    """Fail when AFE ignored the BF16 annotations, which would silently build a W8A8 component."""
    from afe.core.configs import QuantizationPrecision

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


def component_bf16_regions(profile_id: str, profile_parameters: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Return the regions each component runs BF16, checking that the profile ID marks the build mixed.

    compile.py calls it before reading any data, and apply_mixed_precision before marking.
    """
    regions = {}
    for component_id, parameters in profile_parameters.items():
        component_regions = parameters.get("bf16_regions", [])
        if component_regions and (
            parameters["precision"] != "w8a8" or len(set(component_regions)) != len(component_regions)
        ):
            raise ValueError(f"bf16_regions must name distinct regions of a W8A8 {component_id}: {component_regions}")

        known = COMPONENT_BF16_REGIONS[component_id]
        unknown = sorted(set(component_regions) - set(known))
        if unknown:
            raise ValueError(f"unknown {component_id} BF16 regions {unknown}; choose from {list(known)}")

        regions[component_id] = component_regions

    if any(regions.values()) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")

    return regions


def _backbone_region_operations(model: onnx.ModelProto) -> dict[str, list[onnx.NodeProto]]:
    """Find the operations of each backbone BF16 region by structure."""
    graph = index_graph(model)
    blocks = backbone_blocks(model, BACKBONE_BLOCKS, LAYOUT_OPS)
    residual = [node for block in blocks for node in block["residual"]]
    norms = {node.name for node in residual if node.op_type == "LayerNormalization"}

    # Each feature tap normalizes a block's output for the projector, and the projector region starts after them.
    taps = [
        reader
        for block in blocks
        for reader in graph.users[block["residual"][-1].output[0]]
        if reader is not None and reader.op_type == "LayerNormalization" and reader.name not in norms
    ]
    require(len(taps) == FEATURE_TAPS, f"expected {FEATURE_TAPS} feature taps, found {len(taps)}")

    attention = [node for block in blocks if block["windows"] == 1 for node in block["attention"]]
    require(len(attention) == 3 * GLOBAL_ATTENTION_BLOCKS, f"expected {GLOBAL_ATTENTION_BLOCKS} global blocks")

    return {
        "residual": residual,
        "attention_global": attention,
        "projector": upstream_nodes(graph.producers, [FEATURES], {tap.output[0] for tap in taps}),
        "head": upstream_nodes(graph.producers, [SCORES, BOXES], {FEATURES}),
        # The operations whose results leave the backbone, and the layout operations after them.
        "outputs": [node for node in model.graph.node if None in readers(graph.users, node.output[0], LAYOUT_OPS)],
    }


def _decoder_region_operations(model: onnx.ModelProto) -> dict[str, list[onnx.NodeProto]]:
    """Find the operations of each decoder BF16 region by structure."""
    graph = index_graph(model)
    transformer = upstream_nodes(graph.producers, ["dets", "labels"])
    softmaxes = sum(node.op_type == "Softmax" for node in transformer)
    require(softmaxes == DECODER_SOFTMAXES, f"expected {DECODER_SOFTMAXES} decoder softmaxes, found {softmaxes}")

    return {
        "transformer": transformer,
        # The operations whose results leave the decoder, and the layout operations after them.
        "outputs": [node for node in model.graph.node if None in readers(graph.users, node.output[0], LAYOUT_OPS)],
    }


def _promoted(region_operations: dict[str, list[onnx.NodeProto]], regions: list[str]) -> set[str]:
    """Return the names of the operations the regions run BF16.

    Neat cannot run a component whose outputs mix BF16 and INT8, so only the outputs region promotes the
    operations that produce them. It marks their layout operations too, because AFE runs a Concat INT8.
    """
    promoted = {node.name for region in regions for node in region_operations[region] if node.op_type not in LAYOUT_OPS}
    outputs = {node.name for node in region_operations["outputs"]}

    return promoted | outputs if "outputs" in regions else promoted - outputs
