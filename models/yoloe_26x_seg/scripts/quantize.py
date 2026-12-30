"""Provide compile.py with YOLOE-26-seg's quantization settings, the detector's BF16 head marks, and their check."""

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
from surgery import BOX_HEADS, CLASS_EMBEDDINGS, CLASS_HEADS, EMBEDDING, MASK_COEFFICIENTS, MASK_HEADS, STRIDES
from utils.compile_helpers import ENCODERS, annotate_precision, graph_ancestors

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
# The component apply_mixed_precision marks. The encoders are BF16 throughout.
COMPONENT_ID = "detector"
# The detector's BF16 regions, per level: the last box convolution, the class embedding branch's last convolution,
# everything from that embedding to the class logits (the contrast with the normalized text embeddings, the level's
# scale and bias, and the prompt mask), and the mask coefficient branch's last convolution; and once, the prototypes'
# last convolution with its SiLU. BoxDecode refuses carriers of mixed source dtypes ("boxdecode selected carrier
# lineages mix incompatible source dtypes", measured on the DevKit with INT8 prototypes beside the BF16 heads), so the
# mask coefficients and prototypes stay BF16 like the box and class carriers.
BF16_ROLES = ("box_conv", "class_conv", "class_logits", "mask_conv", "proto_conv")
# The prototypes' last convolution and its SiLU, a Sigmoid and the Mul by it.
PROTO_OPERATIONS = ("Conv", "Sigmoid", "Mul")
# The inputs the BF16 class logits read directly: the text encoder's BF16 class embeddings and the prompt mask. The
# marks state the intent only: the compiled mixed MPK's manifest still quantizes both inputs to INT8 on the DSP
# (skills/sima-compile-model/references/model-recipe.md, "A BF16 mark right behind a graph input").
BF16_INPUTS = ("text_embeddings", "prompt_mask")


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
            # Bias correction, as the YOLO26 siblings set it. On YOLOE-26s-seg it moved the mixed build's COCO mask
            # and box mAP50-95 by +0.0003 and +0.0006, within run noise, at the same MLA time (2026-12-29, local
            # builds calibrated on 20 public COCO images in place of the pinned cal set).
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
    """Return the detector graph a build profile compiles, with its declared BF16 regions marked on a copy."""
    roles = _bf16_regions(
        profile_id,
        [component_parameters(MODEL_DIR, profile_id, encoder) for encoder in ENCODERS],
        component_parameters(MODEL_DIR, profile_id, COMPONENT_ID),
    )
    if not roles:
        return model

    marked = copy.deepcopy(model)
    annotate_precision(marked, set(bf16_nodes(marked, roles)), bf16_inputs=BF16_INPUTS)
    onnx.checker.check_model(marked)

    return marked


def bf16_nodes(model: onnx.ModelProto, roles: Sequence[str]) -> list[str]:
    """The names of the detector operations in each role, at every level, in graph order.

    Each role is found from the graph's head tensors, never from an operation's position, so every size of the
    family finds its own operations.
    """
    unknown = sorted(set(roles) - set(BF16_ROLES))
    if unknown:
        raise ValueError(f"unknown BF16 roles: {unknown}; choose from {list(BF16_ROLES)}")

    index = index_graph(model)
    levels = len(STRIDES)
    (prototypes,) = _outputs(model, {"mask_proto": None})
    proto_conv = _conv(index, index.producer(prototypes, "Mul").input[0], MASK_COEFFICIENTS)
    found = {
        "box_conv": {_conv(index, value, 4).name for value in _outputs(model, BOX_HEADS)},
        "class_conv": {_conv(index, value, EMBEDDING).name for value in CLASS_EMBEDDINGS},
        "class_logits": graph_ancestors(model, _outputs(model, CLASS_HEADS), set(CLASS_EMBEDDINGS)),
        "mask_conv": {_conv(index, value, MASK_COEFFICIENTS).name for value in _outputs(model, MASK_HEADS)},
        "proto_conv": graph_ancestors(model, [prototypes], set(proto_conv.input)),
    }
    operations = {node.name: node for node in model.graph.node}
    contrasts = [name for name in found["class_logits"] if operations[name].op_type == "MatMul"]
    proto = sorted(operations[name].op_type for name in found["proto_conv"])
    per_level = (found["box_conv"], found["class_conv"], found["mask_conv"], contrasts)
    if any(len(names) != levels for names in per_level) or proto != sorted(PROTO_OPERATIONS):
        counts = {role: len(names) for role, names in found.items()}
        raise ValueError(
            "expected one box conv, class conv, mask conv and class contrast per level, and the prototypes' conv and "
            f"SiLU: {counts}, {contrasts}, {proto}"
        )

    selected = set().union(*(found[role] for role in roles))

    return [node.name for node in model.graph.node if node.name in selected]


def require_mixed_precision(quantized: Any, marks: dict[str, str]) -> None:
    """Fail when AFE quantized a marked detector operation at another precision, or matched no BF16 mark at all.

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
        raise RuntimeError("Detector operations did not quantize at their marked precision:\n" + "\n".join(mismatches))

    # A region no AFE operation names would otherwise pass unchecked.
    if not matched[QuantizationPrecision.BFLOAT_16.value]:
        raise RuntimeError(f"no quantized detector operation came from a BF16-marked source operation: {dict(matched)}")

    logging.info("Quantized detector operations matched to marks: %s", dict(matched))


def _bf16_regions(
    profile_id: str, encoder_parameters: Sequence[dict[str, Any]], parameters: dict[str, Any]
) -> list[str]:
    if any("bf16_regions" in encoder for encoder in encoder_parameters):
        raise ValueError("only the detector declares bf16_regions")

    selected = list(parameters.get("bf16_regions", []))
    if selected and (parameters["precision"] != "w8a8" or len(set(selected)) != len(selected)):
        raise ValueError(f"bf16_regions must name distinct regions of a W8A8 detector: {selected}")

    if bool(selected) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")

    return selected


def _outputs(model: onnx.ModelProto, heads: dict[str, str | None]) -> list[str]:
    names = [value.name for value in model.graph.output if value.name in heads]
    if names != list(heads):
        raise ValueError(f"expected the detector outputs {list(heads)}, found {names}")

    return names


def _conv(index: Any, value: str, channels: int) -> onnx.NodeProto:
    """The convolution producing value, with this many output channels."""
    node = index.producer(value, "Conv")
    weight = index.constants.get(node.input[1])
    if weight is None or weight.shape[0] != channels:
        raise ValueError(f"expected a {channels}-channel convolution producing {value}")

    return node
