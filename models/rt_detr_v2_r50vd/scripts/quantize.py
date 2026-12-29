"""Provide compile.py with RT-DETRv2 R50vd's BF16 quantization settings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """BF16 weights and activations, which need no calibrated ranges.

    The pinned compiler quantizes GridSample only in BF16, and the proposal head's LayerNorm fails at W8A8, so every
    component of every profile is W16A16.
    """
    from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme

    if parameters != {"precision": "w16a16"}:
        raise ValueError(f"unsupported build parameters {parameters!r}, expected {{'precision': 'w16a16'}}")
    return QuantizationParams(
        calibration_method=SkipCalibration(),
        activation_quantization_scheme=bfloat16_scheme(),
        weight_quantization_scheme=bfloat16_scheme(),
    )
