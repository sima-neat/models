"""Provide compile.py with RT-DETRv2 R50vd-m's quantization settings, BF16 region marks and precision check."""

from __future__ import annotations

import copy
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from utils.compile_helpers import insert_precision_hints, precision_marks

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
# The backbone regions a mixed build profile can run BF16: the transformer layer on the stride-32 map, and the
# decoder's feature maps with the proposal heads, which produce every output of the backbone.
BF16_REGIONS = ("attention", "outputs")
ATTENTION = "/encoder/aifi"
# The ResNet, and the convolutions that fuse its three maps. They run INT8 in every mixed profile.
INT8_LAYERS = ("/resnet/", "/encoder_input_proj", "/encoder/")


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
    int8_weights = quantization_scheme(asymmetric=False, per_channel=True, bits=8)

    if precision == "w8a8":
        return QuantizationParams(
            # Histogram MSE picks each activation range from the calibration images.
            calibration_method=HistogramMSEMethod(int(parameters["calibration_bins"])),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=int8_weights,
            biascorr_type=BiasCorrectionType.REGULAR,
        )

    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=int8_weights,
            # Each token's or pixel's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )

    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )

    raise ValueError(f"unsupported precision: {precision}")


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return a copy of the backbone with the operations of the profile's BF16 regions marked BF16 and their first
    readers INT8, or the backbone unchanged when the profile declares no regions."""
    regions = component_parameters(MODEL_DIR, profile_id, "backbone").get("bf16_regions")
    if not regions:
        return model

    if set(regions) - set(BF16_REGIONS) or len(set(regions)) != len(regions):
        raise ValueError(f"bf16_regions must name distinct regions of {BF16_REGIONS}, got {regions}")
    if "outputs" not in regions:
        raise ValueError("Neat cannot run a backbone whose outputs mix BF16 and INT8, so name the outputs region")

    marked = copy.deepcopy(model)
    # An Identity only names a weight that several layers share.
    found = {
        node.name: region_of(node.name) for node in marked.graph.node if node.op_type not in ("Constant", "Identity")
    }
    missing = sorted(set(regions) - set(found.values()))
    if missing or None not in found.values():
        raise ValueError(f"the backbone has no operations in {missing or INT8_LAYERS}")

    marks = precision_marks(marked, {name for name, region in found.items() if region in regions})
    insert_precision_hints(marked, marks)
    onnx.checker.check_model(marked)

    logging.info("Backbone precision marks: %s for %s", dict(Counter(marks.values())), regions)

    return marked


def region_of(name: str) -> str | None:
    """The region of a backbone operation, or None for the layers that always run INT8 in a mixed profile."""
    if name.startswith(ATTENTION):
        return "attention"
    return None if name.startswith(INT8_LAYERS) else "outputs"


def require_mixed_precision(quantized: Any, regions: list[str]) -> None:
    """Fail when a quantized operation runs at another precision than its region's, or none shows a region's.

    The compiler keeps the ONNX names of the operations it can trace. The others have none to check.
    """
    from afe.core.configs import QuantizationPrecision

    found = Counter()
    wrong = []
    # The quantized model keeps its network private.
    for node in quantized._net.iter_nodes_recursive():
        if getattr(node.ir, "quant_config", None) is None:
            continue

        precision = node.ir.quant_config.quantization_precision.value
        names = sorted({name for name in node.source_node_names or () if name.startswith("/")})
        for region in {region_of(name) for name in names}:
            found[region] += 1
            if precision != (QuantizationPrecision.BFLOAT_16 if region in regions else QuantizationPrecision.INT_8):
                wrong.append(f"{names} runs {precision}")

    logging.info("Named operations of the mixed backbone by region: %s", dict(found))

    if wrong:
        raise RuntimeError("the mixed backbone ignored precision marks:\n" + "\n".join(wrong))
    if missing := {None, *regions} - set(found):
        raise RuntimeError(f"no quantized operation names the regions {missing}, found {dict(found)}")
