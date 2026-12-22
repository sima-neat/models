"""Provide compile.py with LightStereo-S quantization settings, BF16 region marks, and mixed-precision checks."""

from __future__ import annotations

import copy
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from model_utils.onnx_graph import index_graph
from utils.compile_helpers import annotate_precisions

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

# Importing afe leaves the root logger at WARNING, so the recipe logs through its own INFO logger.
LOG = logging.getLogger("lightstereo_s.quantize")
LOG.setLevel(logging.INFO)
MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"
# The parts of the network an INT8 build can run BF16.
BF16_REGIONS = ("readout", "aggregation_tail", "backbone_stem")
# The backbone's first operations, which run once per view: its strided convolution, its first depthwise-separable
# block and the first inverted residual of the next stage.
STEM_FIRST_NODE = "/backbone/conv_stem"
STEM_READERS = ("Clip", "Conv", "Clip", "Conv", "Conv", "Clip", "Conv", "Clip", "Conv")
VIEWS = 2
# The cost aggregation's last upsampling and the skip connection added to it.
TAIL_LAYERS = ("/cost_agg/conv6/", "/cost_agg/redir1/")
# The read-out's softmaxes: one over the disparity bins and one over the blending weights.
READOUT_SOFTMAXES = 2
# The operations the Model Compiler fuses into the convolution or addition before them. A BatchNormalization after a
# ConvTranspose is not one: the Model Compiler quantizes the two separately, so each needs its own mark.
FUSED_READERS = ("Clip", "Relu")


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
    """Return the LightStereo-S graph a build profile compiles, with its declared BF16 regions marked on a copy.

    The Model Compiler gives an ai.sima AnnotatePrecision's precision to the operation that produces its input, and
    to that operation's constants, and later operations keep it. An INT8 mark therefore ends the stem. The aggregation
    tail runs into the read-out, and the read-out to the graph output, so neither needs one.

    A mark between two operations keeps the Model Compiler from fusing them. Each fused group is therefore marked once,
    after its last operation, which gives the precision to the whole group.
    """
    regions = _bf16_regions(profile_id, component_parameters(MODEL_DIR, profile_id, COMPONENT_ID))
    if not regions:
        return model

    marked = copy.deepcopy(model)
    marks = precision_marks(marked, region_operations(marked, regions))
    annotate_precisions(marked, fused_group_marks(marked, marks))
    onnx.checker.check_model(marked)
    return marked


def _bf16_regions(profile_id: str, parameters: dict[str, Any]) -> list[str]:
    """Return the regions the build profile runs BF16, checking that its ID marks it mixed and that no build runs the
    read-out with INT8 weights."""
    regions = list(parameters.get("bf16_regions", []))
    if regions and (parameters["precision"] != "w8a8" or len(set(regions)) != len(regions)):
        raise ValueError(f"bf16_regions must name distinct regions of a W8A8 build: {regions}")
    unknown = sorted(set(regions) - set(BF16_REGIONS))
    if unknown:
        raise ValueError(f"unknown BF16 regions {unknown}, choose from {list(BF16_REGIONS)}")
    if bool(regions) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")
    if parameters["precision"] != "w16a16" and "readout" not in regions:
        raise ValueError(
            f"build profile {profile_id!r} must be w16a16 or list readout in bf16_regions: the read-out mixes weights "
            "of 188 and -1 in one channel, and INT8's single scale for them would about halve the disparity"
        )
    return regions


def region_operations(model: onnx.ModelProto, regions: list[str]) -> dict[str, set[str]]:
    """Return the names of the operations in each region."""
    operations = {
        "readout": readout_operations,
        "aggregation_tail": tail_operations,
        "backbone_stem": stem_operations,
    }
    return {region: {node.name for node in operations[region](model)} for region in regions}


def precision_marks(model: onnx.ModelProto, operations: dict[str, set[str]]) -> dict[str, str]:
    """Return the precision each operation must run at, by name: bfloat16 inside the regions and int8 for the operations
    that read their results.

    fused_group_marks picks the operations to annotate, and require_mixed_precision checks every operation named here.
    Only direct readers are marked, so a region must not end in front of an operation that computes nothing, such as
    a Concat or Slice.
    """
    selected = set().union(*operations.values())
    results = {value for node in model.graph.node if node.name in selected for value in node.output}
    readers = [node.name for node in model.graph.node if node.name not in selected and results.intersection(node.input)]
    return dict.fromkeys(selected, "bfloat16") | dict.fromkeys(readers, "int8")


def fused_group_marks(model: onnx.ModelProto, marks: dict[str, str]) -> dict[str, str]:
    """Return marks with each one moved to the last operation of its fused group.

    A mark moves on only to the operation's sole reader, and never onto one marked with the other precision.
    """
    index = index_graph(model)
    group_marks = {}
    for node in model.graph.node:
        if node.name not in marks:
            continue

        precision = marks[node.name]
        last = node
        while True:
            readers = index.users[last.output[0]]
            # A None reader is the graph output.
            if len(readers) != 1 or readers[0] is None or readers[0].op_type not in FUSED_READERS:
                break
            if marks.get(readers[0].name, precision) != precision:
                break
            last = readers[0]
        group_marks[last.name] = precision

    return group_marks


def downstream_operations(model: onnx.ModelProto, first_nodes: list[onnx.NodeProto]) -> list[onnx.NodeProto]:
    """The first nodes and every operation after them, in graph order."""
    first_names = {node.name for node in first_nodes}
    operations = []
    results: set[str] = set()
    # ONNX lists an operation after the ones it reads from, so one pass finds them all.
    for node in model.graph.node:
        if node.name in first_names or results.intersection(node.input):
            operations.append(node)
            results.update(node.output)

    return operations


def readout_operations(model: onnx.ModelProto) -> list[onnx.NodeProto]:
    """The two softmaxes and every operation after them, in graph order."""
    softmaxes = [node for node in model.graph.node if node.op_type == "Softmax"]
    if len(softmaxes) != READOUT_SOFTMAXES:
        found = [node.name for node in softmaxes]
        raise ValueError(f"expected the read-out's {READOUT_SOFTMAXES} softmaxes, found {found}")
    return downstream_operations(model, softmaxes)


def tail_operations(model: onnx.ModelProto) -> list[onnx.NodeProto]:
    """The cost aggregation's last layers and every operation after them up to the read-out, in graph order."""
    first_nodes = []
    for layer in TAIL_LAYERS:
        nodes = [node for node in model.graph.node if layer in node.name]
        if not nodes:
            raise ValueError(f"expected the cost aggregation's last layers {TAIL_LAYERS}, found no {layer} operation")
        first_nodes += nodes

    readout = {node.name for node in readout_operations(model)}
    operations = [node for node in downstream_operations(model, first_nodes) if node.name not in readout]

    # A None reader is the graph output.
    index = index_graph(model)
    names = {node.name for node in operations}
    readers = [reader for node in operations for value in node.output for reader in index.users[value]]
    ends = [reader for reader in readers if reader is None or reader.name not in names]
    if len(ends) != 1 or ends[0] is None or ends[0].op_type != "Softmax":
        found = ["graph output" if reader is None else reader.name for reader in ends]
        raise ValueError(f"expected the aggregation tail to end at one read-out softmax, found {found}")
    return operations


def stem_operations(model: onnx.ModelProto) -> list[onnx.NodeProto]:
    """The backbone's first ten operations for each view, left view first."""
    first_nodes = [node for node in model.graph.node if STEM_FIRST_NODE in node.name and node.op_type == "Conv"]
    if len(first_nodes) != VIEWS:
        found = [node.name for node in first_nodes]
        raise ValueError(f"expected one {STEM_FIRST_NODE} convolution for each of the {VIEWS} views, found {found}")

    index = index_graph(model)
    operations = []
    for node in first_nodes:
        operations.append(node)
        for operator in STEM_READERS:
            node = index.sole_reader(node, operator)
            operations.append(node)

    return operations


def require_mixed_precision(quantized: Any, model: onnx.ModelProto, regions: list[str]) -> None:
    """Fail when a quantized operation runs at another precision than its marks, a softmax of the read-out left BF16, or
    no operation shows that a region kept BF16.

    model is the unmarked graph. Each quantized operation names the ONNX operations it came from. One fused from both
    sides of a region's boundary may take either precision. Operations without a precision or a mark are not checked.
    """
    from afe.core.configs import QuantizationPrecision

    operations = region_operations(model, regions)
    marks = precision_marks(model, operations)

    bf16_counts, kept_bf16, mismatches = Counter(), set(), []
    unnamed = set(marks)
    # The quantized model keeps its network private.
    for node in quantized._net.iter_nodes_recursive():
        config = getattr(node.ir, "quant_config", None)
        precision = getattr(getattr(config, "quantization_precision", None), "value", None)
        if not isinstance(precision, QuantizationPrecision):
            continue

        operator = type(node.ir.operation).__name__
        if precision == QuantizationPrecision.BFLOAT_16:
            bf16_counts[operator] += 1

        sources = set(node.source_node_names or ())
        unnamed -= sources
        marked = {QuantizationPrecision(marks[name]) for name in sources if name in marks}
        if marked and precision not in marked:
            mismatches.append(f"{operator} from {sorted(sources)}: {precision.value}")
        elif marked == {QuantizationPrecision.BFLOAT_16}:
            kept_bf16.update(region for region, names in operations.items() if sources & names)

    LOG.info("BF16 operations: %s", dict(sorted(bf16_counts.items())))
    LOG.info("Marked operations that no quantized operation names: %s", sorted(unnamed))
    if mismatches:
        raise RuntimeError("operations did not quantize at their marked precision:\n" + "\n".join(mismatches))

    # Operations that lost their source names would otherwise pass unchecked.
    if "readout" in regions and bf16_counts["SoftmaxOp"] != READOUT_SOFTMAXES:
        raise RuntimeError(f"expected {READOUT_SOFTMAXES} BF16 softmaxes, found {bf16_counts['SoftmaxOp']}")
    missing = sorted(set(regions) - kept_bf16)
    if missing:
        raise RuntimeError(f"no quantized operation shows that regions {missing} kept BF16")
