"""How SuperGlue outdoor's matcher is quantized: the Model Compiler configuration for each precision, and the BF16
regions a W8A8 build marks.

compile.py imports this module, and no other stage does. w8a8_mixed quantizes with the W8A8 configuration and marks
the operations of its bf16_regions on a copy of the converted graph to run BF16; the converted graph stays unmarked,
so the check against FP32 runs it in ONNX Runtime. Each region is found by the names the export gives its operations,
and a region without its expected number of operations stops the build, so a changed export cannot silently mark the
wrong operations.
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
# many the matcher's 18 layers on two images have.
BF16_REGIONS = {
    # Each attention's query-key product, softmax over the keys and weighted sum of the values.
    "attention": (r"/layers\.\d+/attention(_1)?/(Einsum|Softmax|Einsum_1)", 108),
    # The hidden state: the descriptors plus the encoded keypoints, then every layer's residual sum.
    "residual": (r"/Add(_\d+)?", 38),
    "encoder": (r"/encoder/encoder\.\d+(_1)?/(Conv|Relu)", 18),
    # The product of the two final projections and the dustbin border around it, which leave the model.
    "outputs": (r"/(Einsum|Concat_2|Concat_3)", 3),
}
# Operations that move values without computing: a region ends at the first other operation that reads it.
LAYOUT_OPS = {"Reshape", "Transpose", "Split", "Concat"}


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for a precision. BF16 activations need no calibration."""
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
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )
    raise ValueError(f"unsupported precision: {precision}")


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the matcher graph a build profile compiles: the input itself, or a copy with its bf16_regions marked.

    ONNX Runtime cannot run the marked graph, so checks against FP32 keep using the unmarked source.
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


def _annotated_operation(node, readers):
    """The operation a precision annotation follows: the Relu the compiler fuses into a convolution, or the node."""
    after = readers[node.output[0]]
    return after[0] if node.op_type == "Conv" and [reader.op_type for reader in after] == ["Relu"] else node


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
    marks = {_annotated_operation(node, readers).name: "bfloat16" for node in promoted.values()}
    for node in promoted.values():
        for output in node.output:
            for reader in _first_operations(readers, output):
                if reader.name not in promoted:
                    marks.setdefault(_annotated_operation(reader, readers).name, "int8")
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
