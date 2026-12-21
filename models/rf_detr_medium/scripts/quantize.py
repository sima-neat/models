"""How RF-DETR Medium is quantized: the Model Compiler configuration for each component's precision, and the BF16
regions a mixed build profile marks in an otherwise INT8 backbone.

compile.py imports quantization_config for each component, and apply_mixed_precision and require_mixed_precision for
the backbone; no other stage imports this module. It loads without the Model Compiler, so the build tests read it on a
host.

A fully INT8 backbone scored 0.4816 COCO val2017 mAP with 50 calibration samples, 12.0% below the published 0.547
(model.yaml). w8a8_mixed_w16a16 keeps the backbone's residual stream, global attention, projector, proposal head and
outputs in BF16 and scored 0.5081 (tests/tests.yaml).
"""

from __future__ import annotations

import copy
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from surgery import GLOBAL_ATTENTION_BLOCKS
from utils.compile_helpers import LAYOUT_OPS, insert_precision_hints, precision_marks, region_operations

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
# Backbone regions a mixed build profile can run BF16 in an otherwise INT8 backbone.
BF16_REGIONS = ("residual", "attention_global", "projector", "head", "outputs")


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


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the backbone graph a build profile compiles: a copy with its declared BF16 regions marked, or the
    converted graph unchanged when the profile declares none."""
    regions = backbone_bf16_regions(
        profile_id,
        component_parameters(MODEL_DIR, profile_id, "backbone"),
        component_parameters(MODEL_DIR, profile_id, "decoder"),
    )
    if not regions:
        return model

    marked = copy.deepcopy(model)
    marks = precision_marks(marked, promoted_operations(region_operations(marked), regions))
    insert_precision_hints(marked, marks)
    onnx.checker.check_model(marked)

    bf16_marks = list(marks.values()).count("bfloat16")
    int8_marks = list(marks.values()).count("int8")
    logging.info("Marked %d backbone operations BF16 and %d INT8 for %s", bf16_marks, int8_marks, regions)

    return marked


def require_mixed_precision(quantized: Any, regions: list[str]) -> None:
    """Fail when AFE ignored the BF16 annotations, which would silently build a W8A8 backbone."""
    from afe.core.configs import QuantizationPrecision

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


def backbone_bf16_regions(profile_id: str, backbone: dict[str, Any], decoder: dict[str, Any]) -> list[str]:
    """Return the backbone regions the build profile runs BF16, checking that its ID marks it mixed.

    compile.py calls it before reading any data, and apply_mixed_precision before marking.
    """
    if "bf16_regions" in decoder:
        raise ValueError("only the backbone declares bf16_regions")

    regions = backbone.get("bf16_regions", [])
    if regions and (backbone["precision"] != "w8a8" or len(set(regions)) != len(regions)):
        raise ValueError(f"bf16_regions must name distinct regions of a W8A8 backbone: {regions}")

    unknown = sorted(set(regions) - set(BF16_REGIONS))
    if unknown:
        raise ValueError(f"unknown BF16 regions {unknown}; choose from {list(BF16_REGIONS)}")

    if bool(regions) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")

    return regions


def promoted_operations(found: dict[str, list[onnx.NodeProto]], regions: list[str]) -> set[str]:
    """Return the names of the operations the regions run BF16.

    Neat cannot run a backbone whose outputs mix BF16 and INT8, so only the outputs region promotes the
    operations that produce them. It marks their layout operations too, because AFE runs a Concat INT8.
    """
    promoted = {node.name for region in regions for node in found[region] if node.op_type not in LAYOUT_OPS}
    outputs = {node.name for node in found["outputs"]}

    return promoted | outputs if "outputs" in regions else promoted - outputs
