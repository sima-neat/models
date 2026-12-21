"""How DA3-Small is quantized: the AFE configuration of its one W8A16 build.

compile.py imports this module, and no other stage does. The build marks no regions, so the converted graph compiles
as published.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for the model. BF16 activations need no calibration."""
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
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            requantization_mode=RequantizationMode.sima,
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )

    raise ValueError(f"unsupported precision: {precision}")
