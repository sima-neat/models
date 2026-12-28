"""Provide compile.py with Cohere encoder quantization settings and quantize its CPU decoder."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """BF16 activations need no calibration. Each token gets its own scale before an INT8-weight operation."""
    from afe.apis.defines import QuantizationParams, SkipCalibration, bfloat16_scheme, quantization_scheme

    precision = parameters["precision"]
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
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
            # The token embedding is also the output projection, so both its Gather and its MatMul quantize.
            op_types_to_quantize=["Gather", "MatMul"],
        )
    onnx.checker.check_model(str(destination))
