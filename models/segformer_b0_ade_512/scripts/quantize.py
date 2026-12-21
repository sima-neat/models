"""How SegFormer-B0 is quantized: the AFE configuration for each precision, and the BF16 regions a W8A8 build marks
and verifies.

compile.py imports this module, and no other stage does. Both W8A8 profiles share one configuration; w8a8_mixed also
marks regions of a copy of the converted graph to run BF16, while the converted graph stays unmarked.

The regions hold the operations INT8 handles worst, while every Linear layer and convolution stays INT8: the
attention softmax over 256 keys, the residual stream's LayerNorms and sums (single channels reach up to 21 times the
median channel's peak in stages 3 and 4), and the GELU. Each region is found by walking the graph from anchor
operations, and the walk fails when a region does not have its expected number of operations, so a changed export
cannot silently mark the wrong operations.
"""

from __future__ import annotations

import copy
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from utils.compile_helpers import (
    GraphIndex,
    annotate_precision,
    first_operations,
    index_graph,
    int8_mark_target,
    producer,
    require_graph,
    sole_reader,
    source_operation,
    variable_inputs,
)

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"
ENCODER_BLOCKS = 8
# The computing operations a W8A8 build can run BF16, by region, and how many each region has.
BF16_REGIONS = {
    # Per block: the attention scores (MatMul), their constant scale (Div), the softmax and the weighted values.
    "attention_core": 4 * ENCODER_BLOCKS,
    # The 24 LayerNorms on the residual stream (two per block, one closing each stage and one after each patch
    # embedding, whose scale and shift start the stage's residual stream) and every block's two residual sums. The six
    # LayerNorms of the key/value spatial reductions stay INT8: only the INT8 key and value layers read them.
    "norms": 24 + 2 * ENCODER_BLOCKS,
    # Per block: the final multiply of the exported GELU, which carries the fused GELU's precision.
    "gelu": ENCODER_BLOCKS,
}
# Operations that move values without computing: a region ends at the first other operation that reads it.
LAYOUT_OPS = {"Reshape", "Transpose", "Split", "Concat"}
# In the mixed build, four patch-embedding LayerNorms normalize INT8 inputs, while the other 20 normalize BF16 inputs.
# AFE lowers all 24 marked LayerNorms' scale and shift as BF16 convolutions.
# Unfused GELUs are identified by their Erf operation.
REGION_BF16_OPERATIONS = {
    "attention_core": {("SoftmaxOp",): 8},
    "norms": {("LayerNormOp",): 20, ("ConvAddActivationOp",): 24},
    "gelu": {("GeluOp", "ErfOp"): 8},
}


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for one component. Only INT8 activations calibrate."""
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
            calibration_method=HistogramMSEMethod(int(parameters["calibration_bins"])),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            biascorr_type=BiasCorrectionType.REGULAR,
        )

    if precision == "w16a16":
        # BF16 uses the SDK's skip-calibration path.
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )

    raise ValueError(f"unsupported precision: {precision}")


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the SegFormer-B0 graph a build profile compiles, with its declared BF16 regions marked on a copy."""
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    regions = _bf16_regions(profile_id, parameters)
    if not regions:
        return model

    marked = copy.deepcopy(model)
    annotate_precision(marked, precision_marks(marked, regions))
    onnx.checker.check_model(marked)

    return marked


def require_mixed_precision(quantized: Any, marks: dict[str, str], regions: list[str]) -> None:
    """Verify source precision marks and the BF16 operation counts after AFE lowering."""
    from afe.core.configs import QuantizationPrecision

    bf16, mismatches = Counter(), []
    for node in quantized._net.iter_nodes_recursive():
        config = getattr(node.ir, "quant_config", None)
        if config is None or config.quantization_precision.value is None:
            continue

        precision = config.quantization_precision.value
        kind = type(node.ir.operation).__name__
        if precision == QuantizationPrecision.BFLOAT_16:
            bf16[kind] += 1

        # LayerNorm's mark applies to its affine convolution, and its normalization is checked by count.
        if kind == "LayerNormOp":
            continue

        marked = {QuantizationPrecision(marks[name]) for name in node.source_node_names or () if name in marks}
        if marked and marked != {precision}:
            mismatches.append(
                f"{node.name} ({kind}): {getattr(precision, 'value', '-')}, "
                f"expected {sorted(item.value for item in marked)} from {node.source_node_names}"
            )

    if mismatches:
        raise RuntimeError("Operations did not quantize at their marked precision:\n" + "\n".join(mismatches))

    _require_bf16_regions(bf16, regions)


def _require_bf16_regions(bf16: Counter[str], regions: list[str]) -> None:
    """Fail when AFE ignored a BF16 mark, which would silently requantize the region to INT8."""
    logging.info("BF16 operations: %s", dict(sorted(bf16.items())))
    expected, found = {}, {}
    for region, counts in REGION_BF16_OPERATIONS.items():
        for kinds, count in counts.items():
            key = f"{region}:{'|'.join(kinds)}"
            expected[key] = count if region in regions else 0
            found[key] = sum(bf16[kind] for kind in kinds)

    if found != expected:
        raise RuntimeError(f"expected BF16 operations by region {expected}, found {found}")


def precision_marks(model: onnx.ModelProto, regions: list[str]) -> dict[str, str]:
    """Return the precision to annotate after each operation, by name: bfloat16 for the regions' operations and int8
    for the operations that first read their results (after a Linear layer's bias).

    AFE gives an annotation's precision to the operation producing its input, and each later operation takes the
    precision its inputs share, so an int8 mark on each first reader ends a region.
    """
    unknown = sorted(set(regions) - set(BF16_REGIONS))
    require_graph(not unknown, f"unknown BF16 regions {unknown}; choose from {list(BF16_REGIONS)}")

    graph = index_graph(model)
    promoted: dict[str, onnx.NodeProto] = {}
    for region in regions:
        operations = {node.name: node for node in REGION_OPERATIONS[region](graph)}
        require_graph(
            len(operations) == BF16_REGIONS[region],
            f"expected {BF16_REGIONS[region]} {region} operations, found {len(operations)}",
        )
        promoted.update(operations)

    marks = dict.fromkeys(promoted, "bfloat16")
    for node in promoted.values():
        for reader in first_operations(graph, node.output[0], LAYOUT_OPS):
            marks.setdefault(int8_mark_target(graph, reader).name, "int8")

    return marks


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


def _attention_core_operations(graph: GraphIndex) -> list[onnx.NodeProto]:
    """Each block's attention scores, constant scale, softmax over the keys and weighted values."""
    operations = []
    for softmax in [node for node in graph.producers.values() if node.op_type == "Softmax"]:
        scale = producer(graph, softmax.input[0], "Div")
        require_graph(scale.input[1] in graph.constants, f"constant attention scale at {scale.name}")
        scores = producer(graph, scale.input[0], "MatMul")
        require_graph(len(variable_inputs(graph, scores)) == 2, f"two activation operands at {scores.name}")
        values = sole_reader(graph, softmax, "MatMul")
        operations += [scores, scale, softmax, values]

    return operations


def _reduces_keys_and_values(graph: GraphIndex, norm: onnx.NodeProto) -> bool:
    """Whether a LayerNorm belongs to a key/value spatial reduction: it reads a convolution and only Linear layers
    read it. A patch embedding's LayerNorm also reads a convolution, but the next LayerNorm and residual sum read it."""
    source = source_operation(graph, norm.input[0], LAYOUT_OPS)
    readers = first_operations(graph, norm.output[0], LAYOUT_OPS)

    return (
        source is not None
        and source.op_type == "Conv"
        and bool(readers)
        and all(reader.op_type == "MatMul" for reader in readers)
    )


def _norm_operations(graph: GraphIndex) -> list[onnx.NodeProto]:
    """The residual stream's LayerNorms, and every residual sum: the Adds of two activations (a bias or GELU Add reads
    a constant).

    AFE splits a LayerNorm into the normalization, which takes its input's precision, and the scale and shift, which
    takes the mark. The patch embeddings' LayerNorms therefore normalize their INT8 convolution's output in INT8 and
    only their scale and shift run BF16, which gives the next LayerNorm a BF16 input.
    """
    return [
        node
        for node in graph.producers.values()
        if (node.op_type == "LayerNormalization" and not _reduces_keys_and_values(graph, node))
        or (node.op_type == "Add" and len(variable_inputs(graph, node)) == 2)
    ]


def _gelu_operations(graph: GraphIndex) -> list[onnx.NodeProto]:
    """Each block's GELU, x * (1 + erf(x / sqrt(2))) / 2 exported as Div, Erf, Add, Mul, Mul, by its last multiply.

    AFE fuses the five operations into one and gives the fused operation the precision annotated at its output; a
    mark inside the pattern would stop the fusion, so only the final multiply is marked.
    """
    operations = []
    for erf in [node for node in graph.producers.values() if node.op_type == "Erf"]:
        divide = producer(graph, erf.input[0], "Div")
        require_graph(divide.input[1] in graph.constants, f"constant GELU scale at {divide.name}")
        shift = sole_reader(graph, erf, "Add")
        gate = sole_reader(graph, shift, "Mul")
        require_graph(divide.input[0] in gate.input, f"GELU gate must read its input at {gate.name}")
        half = sole_reader(graph, gate, "Mul")
        operations.append(half)

    return operations


REGION_OPERATIONS = {
    "attention_core": _attention_core_operations,
    "norms": _norm_operations,
    "gelu": _gelu_operations,
}
