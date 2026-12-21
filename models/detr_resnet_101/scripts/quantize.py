"""How DETR ResNet-101 is quantized: the AFE configuration for each precision, the BF16 regions a W8A8 build marks,
and the post-quantization check that verifies AFE kept the attention BF16.

compile.py imports this module, and no other stage does. w8a8_mixed marks a copy of the converted graph; the
converted graph stays unmarked.

The backbone stays INT8 and the transformer and heads run BF16. BF16 heads alone lost 3 to 4 COCO mAP points to
w16a16; keeping the attention, LayerNorms and residual sums, and feed-forward networks BF16 too recovers most of them
(model.yaml). Each region is found by structure and must have its expected number of operations, so a changed export
cannot silently mark the wrong operations.
"""

from __future__ import annotations

import copy
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from surgery import OUTPUTS
from utils import surgery_helpers as graph
from utils.compile_helpers import (
    annotate_precision,
    attention_operations,
    ffn_operations,
    first_operations,
    head_operations,
    residual_operations,
)

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"
# The operations a W8A8 build can run BF16, by region, and how many each region has.
BF16_REGIONS = {
    # 17 blocks of scores, scale, softmax, weighted values, head merge (Concat) and output projection. 50 Q, K and V
    # Linear layers (MatMul, Add) and their head splits (Reshape, Transpose), with the first cross-attention's queries
    # constant. 17 position embedding Adds, shared by each self-attention's Q and K and by every
    # cross-attention's keys.
    "attention": 319,
    # 30 LayerNorms and the 29 residual sums they normalize.
    "residual": 59,
    # Twelve feed-forward networks of five operations.
    "ffn": 60,
    # The class Linear (MatMul, Add) and the box MLP up to its logits (three MatMul and Add, two Relu).
    "heads": 10,
}
# Operations that move values without computing: a region ends at the first other operation that reads it.
LAYOUT_OPS = {"Reshape", "Transpose", "Split", "Concat"}
# What AFE lowers the attention blocks' BF16 operations to: one softmax per block, and a slice-concat for each of the
# 50 Q, K and V head splits and 17 head merges. The input projection's flatten into tokens is one more, which stays
# INT8 with the backbone.
ATTENTION_BF16_OPERATIONS = {"SoftmaxOp": 17, "SliceConcatOp": 67}


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for a precision. Only INT8 activations need calibration."""
    from afe.apis.defines import (
        BiasCorrectionType,
        HistogramMSEMethod,
        QuantizationParams,
        SkipCalibration,
        bfloat16_scheme,
        quantization_scheme,
    )

    precision = parameters["precision"]
    if precision == "w8a8":
        return QuantizationParams(
            # Histogram MSE picks each activation range from the calibration images.
            calibration_method=HistogramMSEMethod(int(parameters["calibration_bins"])),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            biascorr_type=BiasCorrectionType.REGULAR,
        )

    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )

    raise ValueError(f"unsupported precision: {precision}")


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the graph a build profile compiles: a copy with its declared BF16 regions marked, or the converted graph
    unchanged when the profile declares none."""
    regions = bf16_regions(profile_id, component_parameters(MODEL_DIR, profile_id, COMPONENT_ID))
    if not regions:
        return model

    marked = copy.deepcopy(model)
    marks = precision_marks(marked, regions)
    annotate_precision(marked, marks)
    onnx.checker.check_model(marked)

    bf16_marks = list(marks.values()).count("bfloat16")
    int8_marks = list(marks.values()).count("int8")
    logging.info("Precision marks for %s: %d bfloat16, %d int8", regions, bf16_marks, int8_marks)

    return marked


def bf16_regions(profile_id: str, parameters: dict[str, Any]) -> list[str]:
    """Return the regions the build profile runs BF16, checking that its ID marks it mixed.

    compile.py calls it before reading any data, and apply_mixed_precision before marking.
    """
    regions = list(parameters.get("bf16_regions", []))
    if regions and (parameters["precision"] != "w8a8" or len(set(regions)) != len(regions)):
        raise ValueError(f"bf16_regions must name distinct regions of a W8A8 build: {regions}")

    unknown = sorted(set(regions) - set(BF16_REGIONS))
    if unknown:
        raise ValueError(f"unknown BF16 regions {unknown}; choose from {list(BF16_REGIONS)}")

    if bool(regions) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")

    return regions


def precision_marks(model: onnx.ModelProto, regions: list[str]) -> dict[str, str]:
    """Return the precision to annotate after each operation, by name: bfloat16 for the regions' operations and int8
    for the operations that first read their results.

    AFE gives an annotation's precision to the operation producing its input, and each later operation takes the
    precision its inputs share, so an int8 mark on each first reader ends a region.
    """
    unknown = sorted(set(regions) - set(BF16_REGIONS))
    graph.require(not unknown, f"unknown BF16 regions {unknown}; choose from {list(BF16_REGIONS)}")

    lookup = graph.index(model)
    promoted = {}
    for region in regions:
        operations = {node.name: node for node in _region_operations(lookup, region)}
        graph.require(
            len(operations) == BF16_REGIONS[region],
            f"expected {BF16_REGIONS[region]} {region} operations, found {len(operations)}",
        )
        promoted.update(operations)

    marks = dict.fromkeys(promoted, "bfloat16")
    for node in promoted.values():
        for reader in first_operations(lookup, node.output[0], LAYOUT_OPS):
            marks.setdefault(reader.name, "int8")

    return marks


def _region_operations(lookup: graph.GraphIndex, region: str) -> list[onnx.NodeProto]:
    if region == "attention":
        return attention_operations(lookup, LAYOUT_OPS)
    if region == "residual":
        return residual_operations(lookup)
    if region == "ffn":
        return ffn_operations(lookup)
    if region == "heads":
        return head_operations(lookup, OUTPUTS)

    raise ValueError(f"unknown BF16 region {region!r}; choose from {list(BF16_REGIONS)}")


def operation_counts(quantized: Any) -> tuple[Counter[str], Counter[str]]:
    """Count the quantized operations by type: all of them, and those that run BF16."""
    from afe.core.configs import QuantizationPrecision

    # The quantized model keeps its network private, and AFE renames every node, so count by operation.
    operations, bf16 = Counter(), Counter()
    for node in quantized._net.iter_nodes_recursive():
        config = getattr(node.ir, "quant_config", None)
        if config is None:
            continue

        kind = type(node.ir.operation).__name__
        operations[kind] += 1
        if config.quantization_precision.value == QuantizationPrecision.BFLOAT_16:
            bf16[kind] += 1

    return operations, bf16


def require_mixed_precision(bf16: Counter[str], regions: list[str]) -> None:
    """Fail when AFE ignored a BF16 annotation, which would silently requantize the attention to INT8."""
    logging.info("BF16 operations: %s", dict(sorted(bf16.items())))
    expected = {kind: count if "attention" in regions else 0 for kind, count in ATTENTION_BF16_OPERATIONS.items()}
    found = {kind: bf16[kind] for kind in ATTENTION_BF16_OPERATIONS}
    if not bf16 or found != expected:
        raise RuntimeError(f"expected BF16 attention operations {expected}, found {found}")
