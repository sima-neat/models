"""How LightStereo-S is quantized: the AFE configuration for each precision, and the read-out a mixed W8A8 build runs
BF16.

compile.py imports this module, and no other stage does. apply_mixed_precision marks a copy of the converted graph, so
the converted graph stays unmarked for the fidelity comparison in ONNX Runtime, which cannot run the marks. The
read-out is the two softmaxes and every operation after them: the disparity regression over the 48 bins and the
context upsampling to full resolution. Their INT8 rounding cost LightStereo-S most of the accuracy its plain W8A8
build lost. AFE is imported inside quantization_config, so the module loads on a host without the Model Compiler.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from onnx import helper

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"
# The parts of the network an INT8 build can run BF16.
BF16_REGIONS = ("readout",)


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for a precision.

    Every precision calibrates: each instance normalization ends in a square root, which the Model Compiler runs as
    an INT8 lookup table even when activations are BF16, so its input range comes from the calibration pairs.
    """
    from afe.apis.defines import HistogramMSEMethod, QuantizationParams, bfloat16_scheme, quantization_scheme

    precision = parameters["precision"]
    if precision not in ("w8a8", "w8a16", "w16a16"):
        raise ValueError(f"unsupported precision: {precision}")
    calibration = HistogramMSEMethod(int(parameters["calibration_bins"]))
    if precision == "w8a8":
        return QuantizationParams(
            calibration_method=calibration,
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        )
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=calibration,
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )
    # w16a16
    return QuantizationParams(
        calibration_method=calibration,
        activation_quantization_scheme=bfloat16_scheme(),
        weight_quantization_scheme=bfloat16_scheme(),
    )


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the LightStereo-S graph a build profile compiles, with its declared BF16 regions marked on a copy.

    The Model Compiler gives an ai.sima AnnotatePrecision's precision to the operation that produces its input, and
    to that operation's constants. The read-out runs to the graph output, so no INT8 mark has to end it.
    """
    regions = _bf16_regions(profile_id, component_parameters(MODEL_DIR, profile_id, COMPONENT_ID))
    if not regions:
        return model

    marked = copy.deepcopy(model)
    _annotate(marked, {node.name for node in readout_operations(marked.graph)})
    onnx.checker.check_model(marked)
    return marked


def _bf16_regions(profile_id: str, parameters: dict[str, Any]) -> list[str]:
    """Return the regions the build profile runs BF16, checking that its ID marks it mixed."""
    regions = list(parameters.get("bf16_regions", []))
    if regions and (parameters["precision"] != "w8a8" or len(set(regions)) != len(regions)):
        raise ValueError(f"bf16_regions must name distinct regions of a W8A8 build: {regions}")
    unknown = sorted(set(regions) - set(BF16_REGIONS))
    if unknown:
        raise ValueError(f"unknown BF16 regions {unknown}; choose from {list(BF16_REGIONS)}")
    if bool(regions) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")
    return regions


def readout_operations(graph: onnx.GraphProto) -> list[onnx.NodeProto]:
    """The two softmaxes and every operation after them, in graph order."""
    readers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for name in node.input:
            readers.setdefault(name, []).append(node)
    pending = [node for node in graph.node if node.op_type == "Softmax"]
    names = {node.name for node in pending}
    while pending:
        for name in pending.pop().output:
            for reader in readers.get(name, []):
                if reader.name not in names:
                    names.add(reader.name)
                    pending.append(reader)
    return [node for node in graph.node if node.name in names]


def _annotate(model: onnx.ModelProto, marked: set[str]) -> None:
    """Follow each marked operation with a BF16 AnnotatePrecision that keeps its output name, in place."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marked:
            (value,) = node.output
            node.output[0] = f"{value}/unannotated"
            nodes.append(
                helper.make_node(
                    "AnnotatePrecision",
                    [node.output[0]],
                    [value],
                    name=f"{node.name}/AnnotatePrecision",
                    domain="ai.sima",
                    precision="bfloat16",
                )
            )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.opset_import.append(helper.make_opsetid("ai.sima", 1))
