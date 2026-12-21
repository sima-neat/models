"""How RAFT-Stereo realtime is quantized: the AFE configuration for each precision.

compile.py imports this module, and no other stage does. The configuration is AFE's default_quantization builder
chain, which reaches requantization, channel equalization, smooth quantization and per-token options the plain
QuantizationParams fields do not; it stays in that form until a compile shows the plain fields build the same model.
AFE is imported inside quantization_config, so the module loads on a host without the Model Compiler.
"""

from __future__ import annotations

from typing import Any


def quantization_config(parameters: dict[str, Any]) -> Any:
    """The compiler's activation and weight formats for a precision, calibrated with histogram MSE."""
    from afe.apis.defines import (
        HistogramMSEMethod,
        RequantizationMode,
        bfloat16_scheme,
        default_quantization,
        quantization_scheme,
    )

    precision = parameters["precision"]
    if precision == "w8a8":
        activation = quantization_scheme(asymmetric=True, per_channel=False, bits=8)
        weights = quantization_scheme(asymmetric=False, per_channel=True, bits=8)
    elif precision == "w16a16":
        activation = weights = bfloat16_scheme()
    else:
        raise ValueError(f"unsupported precision: {precision}")
    return (
        default_quantization.with_activation_quantization(activation)
        .with_weight_quantization(weights)
        .with_requantization_mode(RequantizationMode.sima)
        .with_calibration(HistogramMSEMethod(int(parameters["calibration_bins"])))
        .with_channel_equalization(False)
        .with_smooth_quant(False)
        # with_activation_quantization turns per-token quantization on for BF16, which these builds do not use.
        .with_per_token_quant(False)
    )
