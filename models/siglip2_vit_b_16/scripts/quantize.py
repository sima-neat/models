"""How SigLIP 2 ViT-B/16 is quantized: the AFE configuration of each encoder for the precision its build profile
declares.

compile.py imports this module, and no other stage does. Both precisions keep BF16 activations, which need no
calibration; w8a16 adds INT8 weights and scales activations per token. Full INT8 is omitted (see model.yaml).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for one encoder."""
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
