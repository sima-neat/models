"""Provide compile.py with EfficientSAM3 RepViT-M's AFE quantization configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    from afe.apis.defines import QuantizationParams, RequantizationMode, SkipCalibration, bfloat16_scheme

    precision = parameters["precision"]
    if precision != "w16a16":
        raise ValueError(f"unsupported precision: {precision}")

    return QuantizationParams(
        # The graphs hold no operator that needs calibration in BF16: surgery.py and image_model.py replace them.
        calibration_method=SkipCalibration(),
        activation_quantization_scheme=bfloat16_scheme(),
        weight_quantization_scheme=bfloat16_scheme(),
        requantization_mode=RequantizationMode.sima,
        # Only INT8-weight operations scale activations per token.
        per_token_quant=False,
    )
