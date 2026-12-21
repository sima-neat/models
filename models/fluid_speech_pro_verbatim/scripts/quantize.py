"""How Fluid Speech Pro in verbatim mode is quantized: the Model Compiler's configuration for the encoder, and ONNX
Runtime's INT8 weights for the predictor and joiner, which run on the CPU.

compile.py imports it, and no other stage does. No build profile marks a region at another precision.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for the encoder. BF16 activations need no measured ranges, so the
    build takes no calibration data."""
    from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme, quantization_scheme

    precision = parameters["precision"]
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )

    raise ValueError(f"unsupported precision: {precision}")


def quantize_cpu_graph(source: Path, destination: Path) -> None:
    """Quantize one CPU graph's weights to INT8, with activations quantized as it runs."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        # Dynamic quantization needs each MatMul weight as an initializer. ONNX Runtime's basic optimizations
        # fold the Transpose and Reshape the export leaves in front of them.
        folded = Path(directory) / "folded.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(folded)
        ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
        quantize_dynamic(
            folded,
            destination,
            per_channel=True,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["Gather", "LSTM", "MatMul"],
        )

    onnx.checker.check_model(str(destination))
