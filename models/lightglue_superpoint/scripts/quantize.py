"""How LightGlue's matcher is quantized: the Model Compiler configuration for each precision, and the BF16 regions a
W8A8 build marks.

compile.py imports this module, and no other stage does. w8a8 and w8a8_mixed share one configuration; w8a8_mixed also
marks the operations of its bf16_regions on a copy of the converted graph to run BF16, while the converted graph
stays unmarked for numerical fidelity. Each region is found by the names the export gives its operations, and a
region without its expected number of operations stops the build, so a changed export cannot silently mark the wrong
operations.
"""

from __future__ import annotations

import copy
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"
# The operations a W8A8 build can run in BF16: each region's operations by the names the export gives them, and how
# many the matcher's nine layers of self and cross attention on two images have.
BF16_REGIONS = {
    # Each attention's query-key product, softmax over the keys and weighted sum of the values.
    "attention": (r"/layers\.\d+/(self|cross)_attention(_1)?/(Einsum|Softmax|Einsum_1)", 108),
    # The hidden state: every residual sum after a self or cross attention's MLP.
    "residual": (r"/layers\.\d+/Add(_\d+)?", 36),
}
# Operations that move values without computing: a region ends at the first other operation that reads it.
LAYOUT_OPS = {"Reshape", "Transpose", "Split", "Concat", "Slice"}


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for a build."""
    from afe.apis.defines import (
        HistogramMSEMethod,
        QuantizationParams,
        SkipCalibration,
        bfloat16_scheme,
        quantization_scheme,
    )

    precision = parameters["precision"]
    if precision == "w8a8":
        return QuantizationParams(
            # Histogram MSE picks each activation range from the calibration pairs.
            calibration_method=HistogramMSEMethod(int(parameters["calibration_bins"])),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each keypoint's activations get their own INT8 scale before an INT8-weight convolution.
            per_token_quant=True,
        )
    raise ValueError(f"this recipe supports only the declared Modalix BF16 and INT8 builds, not {precision!r}")


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the matcher graph a build profile compiles: the input itself, or a copy with its bf16_regions marked.

    ONNX Runtime cannot run the marked graph, so numerical fidelity keeps comparing against the unmarked source.
    """
    regions = bf16_regions(profile_id, component_parameters(MODEL_DIR, profile_id, COMPONENT_ID))
    if not regions:
        return model

    marked = copy.deepcopy(model)
    _annotate(marked, precision_marks(marked, regions))
    onnx.checker.check_model(marked)
    return marked


def bf16_regions(profile_id: str, parameters: dict[str, Any]) -> list[str]:
    """The regions the build profile runs in BF16, checking that its ID marks it mixed."""
    regions = parameters.get("bf16_regions", [])
    if regions and (parameters["precision"] != "w8a8" or len(set(regions)) != len(regions)):
        raise ValueError(f"bf16_regions must name distinct regions of a W8A8 build: {regions}")
    unknown = sorted(set(regions) - set(BF16_REGIONS))
    if unknown:
        raise ValueError(f"unknown BF16 regions {unknown}; choose from {list(BF16_REGIONS)}")
    if bool(regions) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")
    return regions


def _first_operations(readers, value):
    """The operations that read value, looking through layout operations."""
    operations = []
    for reader in readers[value]:
        if reader.op_type in LAYOUT_OPS:
            for output in reader.output:
                operations.extend(_first_operations(readers, output))
        else:
            operations.append(reader)
    return operations


def precision_marks(model, regions):
    """Return the precision to annotate after each operation, by name: bfloat16 for the regions' operations and int8
    for the operations that first read their results.

    The compiler gives an annotation's precision to the operation producing its input, and each later operation takes
    the precision its inputs share, so an int8 mark on each first reader ends a region.
    """
    readers = defaultdict(list)
    for node in model.graph.node:
        for value in node.input:
            readers[value].append(node)
    promoted = {}
    for region in regions:
        pattern, count = BF16_REGIONS[region]
        operations = [node for node in model.graph.node if re.fullmatch(pattern, node.name)]
        if len(operations) != count:
            raise ValueError(f"expected {count} {region} operations in the export, found {len(operations)}")
        promoted.update({node.name: node for node in operations})
    marks = dict.fromkeys(promoted, "bfloat16")
    for node in promoted.values():
        for reader in _first_operations(readers, node.output[0]):
            marks.setdefault(reader.name, "int8")
    return marks


def _annotate(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Annotate each marked operation's output with its precision for the compiler, in place."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            value = node.output[0]
            node.output[0] = f"{value}/unannotated"
            nodes.append(
                onnx.helper.make_node(
                    "AnnotatePrecision",
                    [node.output[0]],
                    [value],
                    name=f"{node.name}/AnnotatePrecision",
                    domain="ai.sima",
                    precision=marks[node.name],
                )
            )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.opset_import.append(onnx.helper.make_opsetid("ai.sima", 1))
