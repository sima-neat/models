"""How RF-DETR Seg Medium is quantized: the Model Compiler configuration for each component's precision, and the BF16
regions a mixed build profile marks in an otherwise INT8 backbone or decoder.

compile.py imports quantization_config for each component, and component_bf16_regions and apply_mixed_precision for
the components a profile marks; no other stage imports this module. It loads without the Model Compiler, so the build
tests read it on a host.

w8a16_w8a8_mixed keeps the decoder's transformer, which computes the boxes and class logits, and its outputs in BF16
and runs the mask head and mask product INT8. It scored 0.4444 COCO val2017 mask mAP at 32.1 FPS, against
w8a16_w16a16's 0.4516 at 12.1 FPS (tests/tests.yaml). The backbone regions serve the w8a8_mixed_w16a16 recipe
that model.yaml keeps commented out.
"""

from __future__ import annotations

import copy
import logging
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from onnx import helper
from surgery import (
    BACKBONE_BLOCKS,
    BOXES,
    DECODER_LAYERS,
    FEATURES,
    GLOBAL_ATTENTION_BLOCKS,
    SCORES,
    _index,
    _producer,
    _require,
    _sole_reader,
)

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_IDS = ("backbone", "decoder")
# Backbone regions a mixed build profile can run BF16 in an otherwise INT8 backbone.
BACKBONE_BF16_REGIONS = ("residual", "attention_global", "projector", "head", "outputs")
# The decoder's transformer computes the boxes and class logits; the mask head and mask product that only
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
    marks = _precision_marks(marked, _promoted(find_regions(marked), regions))
    _insert_precision_hints(marked, marks)
    onnx.checker.check_model(marked)

    bf16_marks = list(marks.values()).count("bfloat16")
    int8_marks = list(marks.values()).count("int8")
    logging.info("Marked %d %s operations BF16 and %d INT8 for %s", bf16_marks, component_id, int8_marks, regions)

    return marked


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


def _readers(users: defaultdict[str, list[onnx.NodeProto | None]], value: str) -> list[onnx.NodeProto | None]:
    """Return the operations that read value, looking through layout operations; None is a graph output."""
    readers = []
    for user in users[value]:
        if user is not None and user.op_type in LAYOUT_OPS:
            for output in user.output:
                readers.extend(_readers(users, output))
        else:
            readers.append(user)

    return readers


def _upstream(
    producers: dict[str, onnx.NodeProto], values: list[str], stops: Collection[str] = ()
) -> list[onnx.NodeProto]:
    """Return the operations that compute values from the graph inputs, constants and stops."""
    upstream, pending = {}, list(values)
    while pending:
        value = pending.pop()
        node = producers.get(value)
        if value in stops or node is None or node.name in upstream:
            continue
        upstream[node.name] = node
        pending.extend(node.input)

    return list(upstream.values())


def _backbone_blocks(model: onnx.ModelProto) -> list[dict[str, Any]]:
    """Find each encoder block's attention, normalizations, LayerScales and residual Adds by structure."""
    graph = _index(onnx.shape_inference.infer_shapes(model))
    blocks = []
    for softmax in model.graph.node:
        if softmax.op_type != "Softmax" or "/backbone/" not in softmax.name:
            continue

        qk = _producer(graph.producers, softmax.input[0], "MatMul")
        pv = _sole_reader(graph.users, softmax, "MatMul")

        # Q = Transpose(Reshape(Add(bias, MatMul(norm1(x), weight)))).
        q_heads = _producer(graph.producers, _producer(graph.producers, qk.input[0], "Transpose").input[0], "Reshape")
        q_bias = _producer(graph.producers, q_heads.input[0], "Add")
        q_projection = _producer(
            graph.producers, next(name for name in q_bias.input if name not in graph.constants), "MatMul"
        )
        norm1 = _producer(graph.producers, q_projection.input[0], "LayerNormalization")

        (dense,) = _readers(graph.users, pv.output[0])
        _require(dense is not None and dense.op_type == "MatMul", f"attention output projection after {pv.name}")
        (scale1,) = _readers(graph.users, _sole_reader(graph.users, dense, "Add").output[0])
        _require(scale1 is not None and scale1.op_type == "Mul", f"LayerScale after {dense.name}")
        residual1 = _sole_reader(graph.users, scale1, "Add")

        # The attention residual feeds the MLP's normalization and its residual Add.
        following = {node.op_type: node for node in graph.users[residual1.output[0]] if node is not None}
        _require(
            len(graph.users[residual1.output[0]]) == 2 and sorted(following) == ["Add", "LayerNormalization"],
            f"MLP normalization and residual after {residual1.name}",
        )
        residual2 = following["Add"]
        scale2 = _producer(
            graph.producers, next(name for name in residual2.input if name != residual1.output[0]), "Mul"
        )

        blocks.append(
            {
                "windows": graph.shapes[qk.input[0]][0],
                "attention": [qk, softmax, pv],
                "residual": [norm1, scale1, residual1, following["LayerNormalization"], scale2, residual2],
            }
        )

    _require(len(blocks) == BACKBONE_BLOCKS, f"expected {BACKBONE_BLOCKS} backbone blocks, found {len(blocks)}")

    return blocks


def _backbone_region_operations(model: onnx.ModelProto) -> dict[str, list[onnx.NodeProto]]:
    """Find the operations of each backbone BF16 region by structure."""
    graph = _index(model)
    blocks = _backbone_blocks(model)
    residual = [node for block in blocks for node in block["residual"]]
    norms = {node.name for node in residual if node.op_type == "LayerNormalization"}

    # Each feature tap normalizes a block's output for the projector; the projector region starts after them.
    taps = [
        reader
        for block in blocks
        for reader in graph.users[block["residual"][-1].output[0]]
        if reader is not None and reader.op_type == "LayerNormalization" and reader.name not in norms
    ]
    _require(len(taps) == FEATURE_TAPS, f"expected {FEATURE_TAPS} feature taps, found {len(taps)}")

    attention = [node for block in blocks if block["windows"] == 1 for node in block["attention"]]
    _require(len(attention) == 3 * GLOBAL_ATTENTION_BLOCKS, f"expected {GLOBAL_ATTENTION_BLOCKS} global blocks")

    return {
        "residual": residual,
        "attention_global": attention,
        "projector": _upstream(graph.producers, [FEATURES], {tap.output[0] for tap in taps}),
        "head": _upstream(graph.producers, [SCORES, BOXES], {FEATURES}),
        # The operations whose results leave the backbone, and the layout operations after them.
        "outputs": [node for node in model.graph.node if None in _readers(graph.users, node.output[0])],
    }


def _decoder_region_operations(model: onnx.ModelProto) -> dict[str, list[onnx.NodeProto]]:
    """Find the operations of each decoder BF16 region by structure."""
    graph = _index(model)
    transformer = _upstream(graph.producers, ["dets", "labels"])
    softmaxes = sum(node.op_type == "Softmax" for node in transformer)
    _require(softmaxes == DECODER_SOFTMAXES, f"expected {DECODER_SOFTMAXES} decoder softmaxes, found {softmaxes}")

    return {
        "transformer": transformer,
        # The operations whose results leave the decoder, and the layout operations after them.
        "outputs": [node for node in model.graph.node if None in _readers(graph.users, node.output[0])],
    }


def _promoted(region_operations: dict[str, list[onnx.NodeProto]], regions: list[str]) -> set[str]:
    """Return the names of the operations the regions run BF16.

    Neat cannot run a component whose outputs mix BF16 and INT8, so only the outputs region promotes the
    operations that produce them. It marks their layout operations too, because AFE runs a Concat INT8.
    """
    promoted = {node.name for region in regions for node in region_operations[region] if node.op_type not in LAYOUT_OPS}
    outputs = {node.name for node in region_operations["outputs"]}

    return promoted | outputs if "outputs" in regions else promoted - outputs


def _precision_marks(model: onnx.ModelProto, promoted: set[str]) -> dict[str, str]:
    """Mark the promoted operations bfloat16 and the operations that first read their results int8.

    AFE gives an AnnotatePrecision's precision to the operation producing its input, and each later
    operation takes the precision its inputs share, so an INT8 mark on each first reader ends a region.
    """
    users = _index(model).users
    marks = dict.fromkeys(promoted, "bfloat16")
    for node in model.graph.node:
        if node.name in promoted:
            for reader in _readers(users, node.output[0]):
                if reader is not None and reader.name not in promoted:
                    marks[reader.name] = "int8"

    return marks


def _insert_precision_hints(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Follow each marked operation with an AnnotatePrecision of its mark; readers keep the value names."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            _require(len(node.output) == 1, f"one output to annotate at {node.name}")
            value = node.output[0]
            node.output[0] = f"{value}/unannotated"
            nodes.append(
                helper.make_node(
                    "AnnotatePrecision",
                    [node.output[0]],
                    [value],
                    name=f"{node.name}/AnnotatePrecision",
                    domain="ai.sima",
                    precision=marks[node.name],
                )
            )

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.opset_import.append(helper.make_opsetid("ai.sima", 1))
