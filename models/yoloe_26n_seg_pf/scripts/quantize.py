"""Provide compile.py with YOLOE-26-seg-pf's quantization settings, its BF16 head marks, and their check.

Copied from models/yoloe_26s_seg/scripts/quantize.py, with this graph's heads as the BF16 roles.
"""

from __future__ import annotations

import copy
import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from model_utils.onnx_graph import index_graph
from surgery import MASK_COEFFICIENTS, PROPOSAL_LEVELS, STRIDES, VOCABULARY, VOCABULARY_LEVEL
from utils.compile_helpers import annotate_precision, graph_ancestors

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"
# The BF16 regions a mixed profile names: the operations that produce each head. Per level the box distances and
# the mask coefficients, at strides 8 and 16 the proposal logit and the class feature, at stride 32 the vocabulary
# logits, and the prototypes. A mixed profile marks them all: Neat runs one dequantize or cast stage after the model, so
# a model whose heads leave it in INT8 and in BF16 returns only some of them (3 of 12 on the DevKit, 2026-12-26).
BF16_ROLES = ("box_conv", "proposal_conv", "feature_conv", "vocabulary_conv", "mask_conv", "proto_conv")
# The heads a convolution produces, with its output channels, and the heads that end with a convolution's SiLU.
CONV_HEADS = {
    "box_conv": {f"bbox_{level}": 4 for level in range(len(STRIDES))},
    "proposal_conv": {f"proposal_logit_{level}": 1 for level in PROPOSAL_LEVELS},
    "vocabulary_conv": {f"class_logit_{VOCABULARY_LEVEL}": VOCABULARY},
    "mask_conv": {f"mask_coeff_{level}": MASK_COEFFICIENTS for level in range(len(STRIDES))},
}
SILU_HEADS = {
    "feature_conv": [f"class_feature_{level}" for level in PROPOSAL_LEVELS],
    "proto_conv": ["mask_proto"],
}
# A SiLU head's operations: its convolution, then a Sigmoid and the Mul by it.
SILU_OPERATIONS = ("Conv", "Sigmoid", "Mul")


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    from afe.apis.defines import (
        BiasCorrectionType,
        HistogramMSEMethod,
        QuantizationParams,
        SkipCalibration,
        bfloat16_scheme,
        quantization_scheme,
    )

    precision = parameters["precision"]
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )

    if precision == "w8a8":
        return QuantizationParams(
            # Histogram MSE picks each activation range from the calibration images.
            calibration_method=HistogramMSEMethod(int(parameters["calibration_bins"])),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Bias correction, as the YOLO26 siblings set it. At every size it raised w8a8_mixed's box mAP50-95
            # against the FP32 graph's detections on 500 COCO val2017 images, with names by 0.007 to 0.024, at the
            # same speed (local builds calibrated on 20 public COCO images in place of the pinned cal set: with it
            # 2026-12-29 to 30, without it 2026-12-26).
            biascorr_type=BiasCorrectionType.REGULAR,
        )

    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )

    raise ValueError(f"unsupported precision: {precision}")


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the graph a build profile compiles, with its declared BF16 regions marked on a copy."""
    roles = _bf16_regions(profile_id, component_parameters(MODEL_DIR, profile_id, COMPONENT_ID))
    if not roles:
        return model

    marked = copy.deepcopy(model)
    annotate_precision(marked, set(bf16_nodes(marked, roles)))
    onnx.checker.check_model(marked)

    return marked


def bf16_nodes(model: onnx.ModelProto, roles: Sequence[str]) -> list[str]:
    """The names of the operations in each role, at every level it covers, in graph order.

    Each role is found from the graph's head outputs, never from an operation's position, so every size of the
    family finds its own operations.
    """
    unknown = sorted(set(roles) - set(BF16_ROLES))
    if unknown:
        raise ValueError(f"unknown BF16 roles: {unknown}; choose from {list(BF16_ROLES)}")

    index = index_graph(model)
    operations = {node.name: node.op_type for node in model.graph.node}
    selected = set()
    for role in roles:
        heads = CONV_HEADS.get(role) or dict.fromkeys(SILU_HEADS[role])
        found = [value.name for value in model.graph.output if value.name in heads]
        if found != list(heads):
            raise ValueError(f"expected the outputs {list(heads)} for {role}, found {found}")

        for head, channels in heads.items():
            if channels is not None:
                selected.add(_conv(index, head, channels).name)
                continue

            conv = index.producer(index.producer(head, "Mul").input[0], "Conv")
            silu = graph_ancestors(model, [head], set(conv.input))
            if sorted(operations[name] for name in silu) != sorted(SILU_OPERATIONS):
                raise ValueError(f"expected a convolution and its SiLU producing {head}, found {sorted(silu)}")
            selected.update(silu)

    return [node.name for node in model.graph.node if node.name in selected]


def require_mixed_precision(quantized: Any, marks: dict[str, str]) -> None:
    """Fail when AFE quantized a marked operation at another precision, or matched no BF16 mark at all.

    Each AFE operation is matched to the marks of the source operations it names. An operation AFE fused from
    sources on both sides of a region boundary must take one of their precisions, and one with sources on one side must
    take that side's precision.
    """
    from afe.core.configs import QuantizationPrecision

    matched, mismatches = Counter(), []
    for node in quantized._net.iter_nodes_recursive():
        config = getattr(node.ir, "quant_config", None)
        if config is None or config.quantization_precision.value is None:
            continue

        marked = {QuantizationPrecision(marks[name]) for name in node.source_node_names or () if name in marks}
        if not marked:
            continue

        precision = config.quantization_precision.value
        if precision in marked:
            matched[precision.value] += 1
            continue
        mismatches.append(
            f"{node.name} ({type(node.ir.operation).__name__}): {getattr(precision, 'value', '-')}, "
            f"expected {sorted(item.value for item in marked)} from {node.source_node_names}"
        )

    if mismatches:
        raise RuntimeError("Operations did not quantize at their marked precision:\n" + "\n".join(mismatches))

    # A region no AFE operation names would otherwise pass unchecked.
    if not matched[QuantizationPrecision.BFLOAT_16.value]:
        raise RuntimeError(f"no quantized operation came from a BF16-marked source operation: {dict(matched)}")

    logging.info("Quantized operations matched to marks: %s", dict(matched))


def _bf16_regions(profile_id: str, parameters: dict[str, Any]) -> list[str]:
    selected = list(parameters.get("bf16_regions", []))
    if selected and (parameters["precision"] != "w8a8" or sorted(selected) != sorted(BF16_ROLES)):
        raise ValueError(
            f"bf16_regions must name every head region of a W8A8 model once, {list(BF16_ROLES)}: {selected}"
        )

    if bool(selected) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")

    return selected


def _conv(index: Any, value: str, channels: int) -> onnx.NodeProto:
    """The convolution producing value, with this many output channels."""
    node = index.producer(value, "Conv")
    weight = index.constants.get(node.input[1])
    if weight is None or weight.shape[0] != channels:
        raise ValueError(f"expected a {channels}-channel convolution producing {value}")

    return node
