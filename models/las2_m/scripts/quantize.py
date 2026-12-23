"""Provide compile.py with LAS2-M quantization settings, BF16 read-out marks, and mixed-precision checks."""

# Copied from models/lightstereo_s/scripts/quantize.py

from __future__ import annotations

import copy
import logging
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from utils.compile_helpers import annotate_precisions

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

# Importing afe leaves the root logger at WARNING, so the recipe logs through its own INFO logger.
LOG = logging.getLogger("las2_m.quantize")
LOG.setLevel(logging.INFO)
MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"
# The part of the network an INT8 build runs BF16.
BF16_REGIONS = ["readout"]
# The read-out's softmaxes: one over the disparity bins and one over the blending weights.
READOUT_SOFTMAXES = 2


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for a precision.

    Every precision calibrates: each instance normalization ends in a square root, which the Model Compiler runs as
    an INT8 lookup table even when activations are BF16, so its input range comes from the calibration pairs.
    """
    from afe.apis.defines import HistogramMSEMethod, QuantizationParams, bfloat16_scheme, quantization_scheme

    precision = parameters["precision"]
    if precision not in ("w8a8", "w16a16"):
        raise ValueError(f"unsupported precision: {precision}")
    calibration = HistogramMSEMethod(int(parameters["calibration_bins"]))
    if precision == "w8a8":
        return QuantizationParams(
            calibration_method=calibration,
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        )
    # w16a16
    return QuantizationParams(
        calibration_method=calibration,
        activation_quantization_scheme=bfloat16_scheme(),
        weight_quantization_scheme=bfloat16_scheme(),
    )


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the graph a build profile compiles, with the read-out of a W8A8 build marked BF16 on a copy.

    The Model Compiler gives an ai.sima AnnotatePrecision's precision to the operation that produces its input, and
    to that operation's constants. The read-out runs to the graph output, so no mark has to end it.
    """
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    # The read-out mixes weights of 188 and -1 in one channel, which INT8's single scale cannot hold.
    expected = BF16_REGIONS if parameters["precision"] == "w8a8" else []
    if parameters.get("bf16_regions", []) != expected:
        raise ValueError(f"build profile {profile_id!r} must declare bf16_regions {expected}")
    if not expected:
        return model

    marked = copy.deepcopy(model)
    annotate_precisions(marked, {node.name: "bfloat16" for node in readout_operations(marked)})
    onnx.checker.check_model(marked)
    return marked


def readout_operations(model: onnx.ModelProto) -> list[onnx.NodeProto]:
    """The two softmaxes and every operation after them, in graph order."""
    softmaxes = [node.name for node in model.graph.node if node.op_type == "Softmax"]
    if len(softmaxes) != READOUT_SOFTMAXES:
        raise ValueError(f"expected the read-out's {READOUT_SOFTMAXES} softmaxes, found {softmaxes}")

    operations = []
    results: set[str] = set()
    # ONNX lists an operation after the ones it reads from, so one pass finds them all.
    for node in model.graph.node:
        if node.name in softmaxes or results.intersection(node.input):
            operations.append(node)
            results.update(node.output)

    return operations


def quantized_operations(quantized: Any) -> Iterator[tuple[str, Any, set[str]]]:
    """Each quantized operation that has a precision: its type, that precision and the ONNX operations it came from."""
    from afe.core.configs import QuantizationPrecision

    # The quantized model keeps its network private.
    for node in quantized._net.iter_nodes_recursive():
        config = getattr(node.ir, "quant_config", None)
        precision = getattr(getattr(config, "quantization_precision", None), "value", None)
        if isinstance(precision, QuantizationPrecision):
            yield type(node.ir.operation).__name__, precision, set(node.source_node_names or ())


def log_precisions(quantized: Any) -> None:
    """Log how many operations of each type run at each precision, such as GeluOp in BF16."""
    counts = Counter(f"{operator} {precision.value}" for operator, precision, _ in quantized_operations(quantized))
    LOG.info("Operations by precision: %s", dict(sorted(counts.items())))


def require_mixed_precision(quantized: Any, model: onnx.ModelProto) -> None:
    """Fail when a read-out operation did not stay BF16, or when its softmaxes cannot be found.

    model is the unmarked graph. An operation the compiler fused from both sides of the read-out's boundary may take
    either precision.
    """
    from afe.core.configs import QuantizationPrecision

    readout = {node.name for node in readout_operations(model)}
    softmaxes, mismatches = 0, []
    for operator, precision, sources in quantized_operations(quantized):
        if precision == QuantizationPrecision.BFLOAT_16:
            softmaxes += operator == "SoftmaxOp"
        elif sources and sources <= readout:
            mismatches.append(f"{operator} from {sorted(sources)}: {precision.value}")

    if mismatches:
        raise RuntimeError("read-out operations did not quantize as BF16:\n" + "\n".join(mismatches))
    if softmaxes != READOUT_SOFTMAXES:
        raise RuntimeError(f"expected {READOUT_SOFTMAXES} BF16 softmaxes, found {softmaxes}")
