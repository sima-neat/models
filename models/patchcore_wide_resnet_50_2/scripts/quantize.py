"""Provide compile.py with PatchCore Wide ResNet-50-2's Model Compiler quantization settings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    # Deferred so host tests can import this module without the Model Compiler.
    from afe.apis.defines import (
        CalibrationMethod,
        QuantizationParams,
        SkipCalibration,
        bfloat16_scheme,
        quantization_scheme,
    )

    precision = parameters.get("precision")
    if precision == "w8a8":
        return QuantizationParams(
            # MSE picks each activation range from the calibration images, as models/wide_resnet_50_2 does.
            calibration_method=CalibrationMethod.from_str("mse"),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"unsupported precision {precision!r}: this recipe supports only w8a8 and w16a16")
