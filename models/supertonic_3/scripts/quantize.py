"""How Supertonic 3 is quantized: the Model Compiler's configuration for each component's precision.

compile.py imports it, and no other stage does. The vector estimator builds at w8a16 and the vocoder at w16a16; no
build profile marks a region at another precision.
"""

from __future__ import annotations

from typing import Any


def quantization_config(parameters: dict[str, Any]) -> Any:
    """One component's activation and weight formats. BF16 activations need no measured ranges, so neither precision
    calibrates."""
    from afe.apis.defines import (
        QuantizationParams,
        RequantizationMode,
        SkipCalibration,
        bfloat16_scheme,
        quantization_scheme,
    )

    precision = parameters["precision"]
    if precision == "w8a16":
        return QuantizationParams(
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            requantization_mode=RequantizationMode.sima,
            calibration_method=SkipCalibration(),
            per_token_quant=False,
        )

    if precision == "w16a16":
        return QuantizationParams(
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
            requantization_mode=RequantizationMode.sima,
            calibration_method=SkipCalibration(),
            per_token_quant=False,
        )

    raise ValueError(f"unsupported precision: {precision}")
