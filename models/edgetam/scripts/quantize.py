"""How EdgeTAM is quantized: the AFE configuration for each component's precision, and the GELUs a W16A16 image
encoder runs as INT8 lookup tables.

compile.py imports this module, and no other stage does. apply_mixed_precision marks a copy of the converted image
encoder, while the converted graph stays unmarked for the checks against FP32.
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
# The component whose graph apply_mixed_precision marks.
COMPONENT_ID = "image_encoder"
# The GELUs a W16A16 component runs as INT8 lookup tables, by the name of the last operation the export writes each
# as, and how many it has. The compiler builds a BF16 GELU from an erf approximation instead, which is slower and
# agrees less with FP32. The mask decoder's two GELUs are too little work to give it a second precision.
INT8_GELUS = {COMPONENT_ID: (r"/vision/.*/act1?/Mul_1", 27)}
# Operations that move values without computing: a GELU's INT8 ends at the first other operation that reads it.
LAYOUT_OPS = {"Reshape", "Transpose", "Split", "Concat", "Slice", "Squeeze", "Unsqueeze"}


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's calibration and its activation and weight formats for a component's precision.

    Every component calibrates: with BF16 activations its Sin and Cos still run as INT8 lookup tables.
    """
    from afe.apis.defines import HistogramMSEMethod, QuantizationParams, bfloat16_scheme, quantization_scheme

    precision = parameters["precision"]
    if precision not in ("w8a16", "w8a8", "w16a16"):
        raise ValueError(f"unsupported precision: {precision}")
    calibration_method = HistogramMSEMethod(int(parameters["calibration_bins"]))
    if precision == "w8a16":
        return QuantizationParams(
            calibration_method=calibration_method,
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            # Each token's activations get their own INT8 scale before an INT8-weight operation.
            per_token_quant=True,
        )
    if precision == "w8a8":
        return QuantizationParams(
            calibration_method=calibration_method,
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
        )
    # w16a16
    return QuantizationParams(
        calibration_method=calibration_method,
        activation_quantization_scheme=bfloat16_scheme(),
        weight_quantization_scheme=bfloat16_scheme(),
    )


def int8_gelus(component: str, parameters: dict[str, Any]) -> bool:
    """Whether the component's GELUs run as INT8 lookup tables: those INT8_GELUS lists, in a W16A16 component."""
    return parameters["precision"] == "w16a16" and component in INT8_GELUS


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the image encoder graph a build profile compiles: a copy with its GELUs marked INT8 when the profile
    runs it W16A16, or the converted graph unchanged.

    ONNX Runtime cannot run the marked graph, so checks against FP32 keep using the converted graph.
    """
    if not int8_gelus(COMPONENT_ID, component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)):
        return model

    marked = copy.deepcopy(model)
    _annotate(marked, gelu_marks(marked, COMPONENT_ID))
    onnx.checker.check_model(marked)
    return marked


def gelu_marks(model: onnx.ModelProto, component: str) -> dict[str, str]:
    """Return the precision to annotate after each operation, by name: int8 for the component's GELUs and bfloat16
    for the operations that first read them.

    The compiler fuses the five operations the export writes a GELU as, and gives the annotation after the last one
    to the fused GELU. Each later operation takes the precision its inputs share, so a mark on each first reader ends
    the GELU's INT8.
    """
    pattern, count = INT8_GELUS[component]
    gelus = [node for node in model.graph.node if re.fullmatch(pattern, node.name)]
    if len(gelus) != count:
        raise ValueError(f"expected {count} {component} GELUs, found {len(gelus)}")
    readers = defaultdict(list)
    for node in model.graph.node:
        for value in node.input:
            readers[value].append(node)

    marks = {gelu.name: "int8" for gelu in gelus}
    for gelu in gelus:
        for reader in _first_operations(readers, gelu.output[0]):
            marks.setdefault(_annotated_operation(reader, readers).name, "bfloat16")
    return marks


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
