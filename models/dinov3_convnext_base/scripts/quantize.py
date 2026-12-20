"""How DINOv3 ConvNeXt Base is quantized: the Model Compiler configuration for each precision it supports.

compile.py imports quantization_config for its one component; no other stage imports this module. Every build keeps
BF16 activations, which take no calibrated ranges, and no build marks mixed-precision regions. model.yaml declares
only w16a16 for now; the w8a16 configuration stays for the build its comment describes. AFE is imported inside the
function, so the module loads on a host without the Model Compiler.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for one component. BF16 activations need no calibrated ranges."""
    from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme, quantization_scheme

    precision = parameters["precision"]
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each position's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"this recipe supports only the declared Modalix BF16-activation builds, not {precision!r}")
