"""How NetVLAD is quantized: the Model Compiler configuration for each precision, the INT8 encoder a W8A8 build marks,
and the post-quantization check that verifies AFE kept those encoder convolutions in INT8.

compile.py imports this module, and no other stage does. Every build calibrates: AFE has no BF16 Sqrt, so even with
BF16 activations the VLAD norm's Sqrt runs as an INT8 lookup table whose input range Histogram MSE measures.

w8a8_mixed quantizes with the W8A16 configuration, and apply_mixed_precision marks a copy of the converted graph so
that the VGG16 encoder runs W8A8 up to conv5_3 while conv5_3 and the pooling keep BF16 activations (its
bf16_regions: [pooling]). INT8 activations from conv5_3 on drop the descriptor to 0.41 cosine with float.
"""

from __future__ import annotations

import copy
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from surgery import ENCODER_CONFIG, ENCODER_SCOPE
from utils.compile_helpers import annotate_precision

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

# Importing afe installs a root handler at WARNING, so the recipe logs through its own INFO logger.
LOG = logging.getLogger("netvlad.quantize")
LOG.setLevel(logging.INFO)
MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"
ENCODER_CONVOLUTIONS = sum(item != "M" for item in ENCODER_CONFIG)


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for a precision. Every build calibrates with Histogram MSE."""
    from afe.apis.defines import HistogramMSEMethod, QuantizationParams, bfloat16_scheme, quantization_scheme

    precision = parameters["precision"]
    if precision not in ("w8a8", "w8a16", "w16a16"):
        raise ValueError(f"unsupported precision: {precision}")

    calibration_bins = int(parameters["calibration_bins"])
    if precision in ("w8a8", "w8a16"):
        # The W8A8 build quantizes as W8A16 too, and its INT8 marks make the encoder W8A8 (bf16_regions). A BF16 mark
        # on the pooling instead would store the WPCA's 134M weights in BF16, twice the bytes the MLA reads per frame.
        return QuantizationParams(
            calibration_method=HistogramMSEMethod(calibration_bins),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )

    # w16a16
    return QuantizationParams(
        calibration_method=HistogramMSEMethod(calibration_bins),
        activation_quantization_scheme=bfloat16_scheme(),
        weight_quantization_scheme=bfloat16_scheme(),
    )


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the NetVLAD graph a build profile compiles: the input itself, or a copy with its encoder marked INT8 up
    to conv5_3."""
    if not bf16_regions(profile_id, component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)):
        return model

    marked = copy.deepcopy(model)
    annotate_precision(marked, encoder_marks(marked))
    onnx.checker.check_model(marked)

    return marked


def bf16_regions(profile_id: str, parameters: dict[str, Any]) -> list[str]:
    """The regions a W8A8 build runs above W8A8, checking that the build profile's ID marks it mixed.

    W8A8 needs the pooling in BF16: with INT8 activations from conv5_3 on, the descriptor keeps 0.41 cosine.
    """
    regions = parameters.get("bf16_regions", [])
    if (parameters["precision"] == "w8a8") != (regions == ["pooling"]):
        raise ValueError(f"a W8A8 build, and only a W8A8 build, runs bf16_regions: [pooling]; found {regions}")

    if bool(regions) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")

    return regions


def encoder_marks(model: onnx.ModelProto) -> dict[str, str]:
    """Mark the VGG16 encoder's operations int8, except conv5_3, which returns to bfloat16.

    AFE gives an AnnotatePrecision's precision to the operation producing its input, and each later operation takes
    the precision its inputs share. So the per-cell normalization that reads conv5_3 inherits BF16 unmarked: a mark
    on its ReduceL2 would split the ReduceL2, Clip and Div that AFE fuses into one L2Norm, and leave a Clip the MLA
    compiler rejects.
    """
    encoder = [node for node in model.graph.node if node.name.startswith(ENCODER_SCOPE)]
    marks = {node.name: "int8" for node in encoder[:-1]}
    marks[encoder[-1].name] = "bfloat16"

    return marks


def require_mixed_precision(quantized: Any) -> None:
    """Fail unless AFE ran exactly the encoder's convolutions before conv5_3 in INT8, as the marks ask."""
    from afe.core.configs import QuantizationPrecision

    # The quantized model keeps its network private, and AFE renames every node, so count by operation.
    counts = Counter(
        type(node.ir.operation).__name__
        for node in quantized._net.iter_nodes_recursive()
        if getattr(node.ir, "quant_config", None) is not None
        and node.ir.quant_config.quantization_precision.value == QuantizationPrecision.INT_8
    )
    LOG.info("INT8 operations: %s", dict(sorted(counts.items())))
    if counts["ConvAddActivationOp"] != ENCODER_CONVOLUTIONS - 1:
        raise RuntimeError(
            f"expected the encoder's {ENCODER_CONVOLUTIONS - 1} convolutions before conv5_3 in INT8, "
            f"found {dict(counts)}"
        )
