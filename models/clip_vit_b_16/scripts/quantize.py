"""Provide compile.py with CLIP ViT-B/16's AFE quantization configurations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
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
            # Scale each token's activations before an INT8-weight operation.
            per_token_quant=True,
        )
    if precision == "w16a16":
        scheme = bfloat16_scheme()
        return QuantizationParams(
            activation_quantization_scheme=scheme,
            weight_quantization_scheme=scheme,
            requantization_mode=RequantizationMode.sima,
            calibration_method=SkipCalibration(),
            per_token_quant=False,
        )
    raise ValueError(f"unsupported precision: {precision}")
