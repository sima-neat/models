"""How Nemotron 3.5 ASR Streaming 320 ms is quantized: the Model Compiler's configuration for the cached encoder, and
ONNX Runtime's INT8 weights for the predictor and joiner, which run on the CPU.

compile.py imports it, and no other stage does. The encoder keeps BF16 activations, so it needs no calibration data,
and no build profile marks a region at another precision.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

# ONNX Runtime threads while it folds a CPU graph's constants.
CPU_QUANTIZATION_THREADS = 2


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for the encoder. BF16 activations need no calibration."""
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
    """Write a CPU graph with INT8 weights that ONNX Runtime scales from each input at run time."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        # Dynamic quantization takes a MatMul weight only as an initializer, so ONNX Runtime first folds the
        # Transpose and Reshape the export left in front of the weights.
        folded = Path(directory) / "folded.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_QUANTIZATION_THREADS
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
