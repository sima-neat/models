"""Provide compile.py with EfficientSAM ViT-T's quantization settings for each precision."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's calibration and its activation and weight formats for a component's precision.

    Both precisions calibrate: with BF16 activations the decoder's Sin and Cos still run as INT8 lookup tables, and the
    operator database lists the Sqrt in the encoder's neck normalizations and in the decoder's as INT8 only.
    """
    # Deferred so host tests can import this module without the Model Compiler.
    from afe.apis.defines import HistogramMSEMethod, QuantizationParams, bfloat16_scheme, quantization_scheme

    precision = parameters["precision"]
    calibration_method = HistogramMSEMethod(int(parameters["calibration_bins"]))
    if precision == "w8a8":
        return QuantizationParams(
            calibration_method=calibration_method,
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=calibration_method,
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"unsupported precision: {precision}")
