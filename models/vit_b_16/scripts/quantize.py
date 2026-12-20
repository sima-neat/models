"""The Model Compiler's quantization settings for each ViT-B/16 precision.

compile.py imports quantization_config and passes it to quantize(). Both precisions keep BF16 activations, which need
no calibration. AFE is imported inside the function, so the module loads on a host without the Model Compiler.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for one component."""
    from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme, quantization_scheme

    precision = parameters.get("precision")
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"unsupported precision {precision!r}: this recipe supports only w8a16 and w16a16")
