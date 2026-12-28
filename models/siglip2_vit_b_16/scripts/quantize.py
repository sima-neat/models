"""Provide compile.py with SigLIP 2 ViT-B/16's AFE quantization configurations."""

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
        activation = bfloat16_scheme()
        weights = quantization_scheme(asymmetric=False, per_channel=True, bits=8)
    elif precision == "w16a16":
        activation = weights = bfloat16_scheme()
    else:
        raise ValueError(f"unsupported precision: {precision}")
    return QuantizationParams(
        activation_quantization_scheme=activation,
        weight_quantization_scheme=weights,
        requantization_mode=RequantizationMode.sima,
        calibration_method=SkipCalibration(),
        per_token_quant=precision == "w8a16",
    )
