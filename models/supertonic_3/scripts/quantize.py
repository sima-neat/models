"""Provide compile.py with Supertonic 3's per-component quantization settings (W8A16 estimator, W16A16 vocoder)."""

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
