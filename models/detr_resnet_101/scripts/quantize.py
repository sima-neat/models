"""How DETR ResNet-101 is quantized: the AFE configuration for each precision, and the BF16 regions a W8A8 build marks.

compile.py imports this module, and no other stage does. w8a8_mixed marks a copy of the converted graph; the
converted graph stays unmarked.

The backbone stays INT8 and the transformer and heads run BF16. BF16 heads alone lost 3 to 4 COCO mAP points to
w16a16; keeping the attention, LayerNorms and residual sums, and feed-forward networks BF16 too recovers most of them
(model.yaml). Each region is found by structure and must have its expected number of operations, so a changed export
cannot silently mark the wrong operations.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from onnx import helper
from surgery import OUTPUTS, GraphIndex, _constant_operand, _index, _producer, _require, _sole_reader

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"
# The operations a W8A8 build can run BF16, by region, and how many each region has.
BF16_REGIONS = {
    # 17 blocks of scores, scale, softmax, weighted values, head merge (Concat) and output projection; 50 Q, K and V
    # Linear layers (MatMul, Add) and their head splits (Reshape, Transpose), the first cross-attention's queries being
    # a constant; and 17 position embedding Adds, shared by each self-attention's Q and K and by every
    # cross-attention's keys.
    "attention": 319,
    # 30 LayerNorms and the 29 residual sums they normalize.
    "residual": 59,
    # Twelve feed-forward networks of five operations.
    "ffn": 60,
    # The class Linear (MatMul, Add) and the box MLP up to its logits (three MatMul and Add, two Relu).
    "heads": 10,
}
# Operations that move values without computing: a region ends at the first other operation that reads it.
LAYOUT_OPS = {"Reshape", "Transpose", "Split", "Concat"}


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for a precision. Only INT8 activations need calibration."""
    from afe.apis.defines import (
        BiasCorrectionType,
        HistogramMSEMethod,
        QuantizationParams,
        SkipCalibration,
        bfloat16_scheme,
        quantization_scheme,
    )

    precision = parameters["precision"]
    if precision == "w8a8":
        return QuantizationParams(
            # Histogram MSE picks each activation range from the calibration images.
            calibration_method=HistogramMSEMethod(int(parameters["calibration_bins"])),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            biascorr_type=BiasCorrectionType.REGULAR,
        )

    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )

    raise ValueError(f"unsupported precision: {precision}")


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the graph a build profile compiles: a copy with its declared BF16 regions marked, or the converted graph
    unchanged when the profile declares none."""
    regions = bf16_regions(profile_id, component_parameters(MODEL_DIR, profile_id, COMPONENT_ID))
    if not regions:
        return model

    marked = copy.deepcopy(model)
    marks = precision_marks(marked, regions)
    _annotate(marked, marks)
    onnx.checker.check_model(marked)

    bf16_marks = list(marks.values()).count("bfloat16")
    int8_marks = list(marks.values()).count("int8")
    logging.info("Precision marks for %s: %d bfloat16, %d int8", regions, bf16_marks, int8_marks)

    return marked


def bf16_regions(profile_id: str, parameters: dict[str, Any]) -> list[str]:
    """Return the regions the build profile runs BF16, checking that its ID marks it mixed.

    compile.py calls it before reading any data, and apply_mixed_precision before marking.
    """
    regions = list(parameters.get("bf16_regions", []))
    if regions and (parameters["precision"] != "w8a8" or len(set(regions)) != len(regions)):
        raise ValueError(f"bf16_regions must name distinct regions of a W8A8 build: {regions}")

    unknown = sorted(set(regions) - set(BF16_REGIONS))
    if unknown:
        raise ValueError(f"unknown BF16 regions {unknown}; choose from {list(BF16_REGIONS)}")

    if bool(regions) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")

    return regions


def _head_operations(graph: GraphIndex) -> list[onnx.NodeProto]:
    """Every operation between the decoder's last LayerNorm and the two outputs."""
    found: dict[str, onnx.NodeProto] = {}
    pending = list(OUTPUTS)
    while pending:
        node = graph.producers.get(pending.pop())
        if node is None or node.name in found or node.op_type == "LayerNormalization":
            continue
        found[node.name] = node
        pending.extend(node.input)

    return list(found.values())


def _projection_operations(graph: GraphIndex, value: str) -> list[onnx.NodeProto]:
    """The Linear layer (MatMul, Add) that projects an attention's Q, K or V, the layout operations that split it into
    heads, and the position embedding it reads."""
    if value in graph.constants:  # The first cross-attention's queries are a folded constant.
        return []

    node, layout = graph.producers[value], []
    while node.op_type in LAYOUT_OPS:
        layout.append(node)
        node = graph.producers[node.input[0]]
    _require(node.op_type == "Add", f"expected the projection bias producing {value}")

    projection = _producer(graph, _constant_operand(graph, node)[0], "MatMul")
    operations = [projection, node, *layout]

    embedding = graph.producers.get(projection.input[0])
    if embedding is not None and embedding.op_type == "Add" and len(set(embedding.input) & set(graph.constants)) == 1:
        operations.append(embedding)

    return operations


def _attention_operations(graph: GraphIndex) -> list[onnx.NodeProto]:
    """Every attention block's Q, K and V projections, scores, softmax, weighted values, head merge and output
    projection.

    AFE runs a layout operation at the global precision unless it is marked, so the head split and merge inside a block
    are marked too. The Split has eight outputs and cannot carry a mark; its slices take the precision of their input.
    """
    operations = []
    for softmax in [node for node in graph.producers.values() if node.op_type == "Softmax"]:
        scale = _producer(graph, softmax.input[0], "Mul")
        scores = _producer(graph, scale.input[0], "Einsum")
        values = _sole_reader(graph, softmax, "Einsum")
        split = _sole_reader(graph, values, "Split")
        packed = graph.users[split.output[0]][0]
        projection = _sole_reader(graph, packed, "Conv")
        operations += [scores, scale, softmax, values, packed, projection]
        for value in (*scores.input, values.input[1]):
            operations += _projection_operations(graph, value)

    return operations


def _residual_operations(graph: GraphIndex) -> list[onnx.NodeProto]:
    """Every LayerNorm and the residual sum it normalizes."""
    operations = []
    for norm in [node for node in graph.producers.values() if node.op_type == "LayerNormalization"]:
        operations.append(norm)
        source = graph.producers[norm.input[0]]
        if source.op_type == "Add":  # The decoder's last LayerNorm reads the final layer's LayerNorm instead.
            operations.append(source)

    return operations


def _ffn_operations(graph: GraphIndex) -> list[onnx.NodeProto]:
    """Every layer's feed-forward network: two Linear layers (MatMul, Add) around a Relu.

    The backbone's Relus read convolutions. The box head's MLP has the same shape as a feed-forward network, but
    its second Linear feeds a Relu rather than a residual sum.
    """
    operations = []
    for relu in [node for node in graph.producers.values() if node.op_type == "Relu"]:
        expand = graph.producers[relu.input[0]]
        variables = [value for value in expand.input if value not in graph.constants]
        linear = graph.producers.get(variables[0]) if expand.op_type == "Add" and len(variables) == 1 else None
        if linear is None or linear.op_type != "MatMul":
            continue

        contract = _sole_reader(graph, relu, "MatMul")
        reduce = _sole_reader(graph, contract, "Add")
        if [reader.op_type for reader in graph.users[reduce.output[0]] if reader is not None] == ["Add"]:
            operations += [linear, expand, relu, contract, reduce]

    return operations


REGION_OPERATIONS = {
    "attention": _attention_operations,
    "residual": _residual_operations,
    "ffn": _ffn_operations,
    "heads": _head_operations,
}


def _first_operations(graph: GraphIndex, value: str) -> list[onnx.NodeProto]:
    """The operations that read value, looking through layout operations."""
    operations = []
    for reader in graph.users[value]:
        if reader is None:
            continue

        if reader.op_type in LAYOUT_OPS:
            for output in reader.output:
                operations += _first_operations(graph, output)
        else:
            operations.append(reader)

    return operations


def precision_marks(model: onnx.ModelProto, regions: list[str]) -> dict[str, str]:
    """Return the precision to annotate after each operation, by name: bfloat16 for the regions' operations and int8
    for the operations that first read their results.

    AFE gives an annotation's precision to the operation producing its input, and each later operation takes the
    precision its inputs share, so an int8 mark on each first reader ends a region.
    """
    unknown = sorted(set(regions) - set(BF16_REGIONS))
    _require(not unknown, f"unknown BF16 regions {unknown}; choose from {list(BF16_REGIONS)}")

    graph = _index(model)
    promoted = {}
    for region in regions:
        operations = {node.name: node for node in REGION_OPERATIONS[region](graph)}
        _require(
            len(operations) == BF16_REGIONS[region],
            f"expected {BF16_REGIONS[region]} {region} operations, found {len(operations)}",
        )
        promoted.update(operations)

    marks = dict.fromkeys(promoted, "bfloat16")
    for node in promoted.values():
        for reader in _first_operations(graph, node.output[0]):
            marks.setdefault(reader.name, "int8")

    return marks


def _annotate(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Annotate each marked operation's output with its precision for AFE, in place."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            _require(len(node.output) == 1, f"one output to annotate at {node.name}")
            value = node.output[0]
            node.output[0] = f"{value}/unannotated"
            nodes.append(
                helper.make_node(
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
    model.opset_import.append(helper.make_opsetid("ai.sima", 1))
