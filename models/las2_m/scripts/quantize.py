"""Provide compile.py with LAS2-M quantization settings, precision marks per region, and mixed-precision checks."""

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
from model_utils.onnx_graph import GraphIndex, index_graph
from utils.compile_helpers import annotate_precisions

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

# Importing afe leaves the root logger at WARNING, so the recipe logs through its own INFO logger.
LOG = logging.getLogger("las2_m.quantize")
LOG.setLevel(logging.INFO)
MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"
# The precision an operation runs at unless a mark changes it.
BASE_PRECISIONS = {"w8a8": "int8", "w16a16": "bfloat16"}
# The parts of the network that a build can move to the other precision, by the start of their operations' names. The
# right view's layers repeat the left view's names with a number appended. The read-out has no names of its own: it is
# the two softmaxes and every operation after them.
READOUT = "readout"
STEM = "backbone_stem"
REGIONS = {
    "views": ["/Slice"],
    STEM: ["/network/fnet/backbone/proj", "/network/fnet/backbone/stages_0/"],
    "backbone_stage1": ["/network/fnet/backbone/stages_1/"],
    "backbone_stage2": ["/network/fnet/backbone/stages_2/"],
    "backbone_stage3": ["/network/fnet/backbone/stages_3/"],
    # The pyramid's two smaller maps, then the features at a quarter of the frame's size.
    "pyramid_coarse": ["/network/fnet/fpn_layer4", "/network/fnet/fpn_layer3"],
    "pyramid_fine": ["/network/fnet/fpn_layer2"],
    # The instance normalizations of both views' features.
    "feature_norms": ["/network/fnet/", "/network/fnet_1/"],
    # The shifted right features, their products with the left ones and the means of those.
    "cost_volume": ["/network/Conv", "/network/Mul", "/network/ReduceMean", "/network/Concat"],
    # The cost aggregation at a quarter, an eighth and a sixteenth of the frame's size, and its image attention.
    "aggregation_4": ["/network/cost_agg/conv0/"],
    "aggregation_8": ["/network/cost_agg/conv1/", "/network/cost_agg/conv2/"],
    "aggregation_16": ["/network/cost_agg/conv3/", "/network/cost_agg/conv4/"],
    "aggregation_attention": ["/network/cost_agg/att"],
    # Its two upsampling steps, each with the skip connection added to it and their sum.
    "aggregation_up": ["/network/cost_agg/conv5/", "/network/cost_agg/redir2/", "/network/cost_agg/"],
    "aggregation_tail": [
        "/network/cost_agg/conv6/",
        "/network/cost_agg/redir1/",
        "/network/cost_agg/Add_1",
        "/network/cost_agg/Relu_1",
    ],
    # The layers that give the read-out its blending weights from the left view.
    "context": ["/network/refine_", "/network/stem_2/"],
}
# The read-out's softmaxes: one over the disparity bins and one over the blending weights.
READOUT_SOFTMAXES = 2
# The operations the export writes one GELU as, which the Model Compiler fuses again.
GELU_OPERATIONS = ["Div", "Erf", "Add", "Mul", "Mul"]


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
    """Return the graph a build profile compiles: a copy marked where its operations change precision.

    The Model Compiler gives an ai.sima AnnotatePrecision's precision to the operation that produces its input, and to
    that operation's constants. Later operations keep it while their inputs agree on it.
    """
    parameters = component_parameters(MODEL_DIR, profile_id, COMPONENT_ID)
    marked = copy.deepcopy(model)
    annotate_precisions(marked, precision_marks(marked, parameters))
    onnx.checker.check_model(marked)

    return marked


def moved_regions(parameters: dict[str, Any]) -> tuple[list[str], str]:
    """The regions a build runs at the other precision than its own, and that precision."""
    base = BASE_PRECISIONS[parameters["precision"]]
    key, other = ("bf16_regions", "bfloat16") if base == "int8" else ("int8_regions", "int8")
    regions = parameters.get(key, [])
    unknown = sorted(set(regions) - {*REGIONS, READOUT})
    if unknown or len(set(regions)) != len(regions):
        raise ValueError(f"{key} must name distinct regions of {[*REGIONS, READOUT]}: {regions}")
    # The read-out mixes weights of 188 and -1 in one channel, which INT8's single scale cannot hold.
    if (READOUT in regions) != (base == "int8"):
        raise ValueError(f"the read-out must run BF16, {key} gives {regions}")

    return regions, other


def operation_precisions(model: onnx.ModelProto, parameters: dict[str, Any]) -> dict[str, str]:
    """The precision each ONNX operation must run at, by name.

    A GELU runs INT8 also in a BF16 region: one table lookup, where the Model Compiler builds a BF16 GELU from an
    approximation of erf. The stem's GELUs follow their region: their inputs reach past 80 while half of them are near
    1 or below, less than two steps of an INT8 table.
    """
    regions = operation_regions(model)
    moved, other = moved_regions(parameters)
    base = BASE_PRECISIONS[parameters["precision"]]
    precisions = {name: other if region in moved else base for name, region in regions.items()}
    for gelu in gelu_operations(model):
        if regions[gelu[0]] != STEM:
            precisions.update(dict.fromkeys(gelu, "int8"))

    return precisions


def precision_marks(model: onnx.ModelProto, parameters: dict[str, Any]) -> dict[str, str]:
    """The operations to annotate, by name: those that leave the build's base precision, and those that first read
    their results and return to it.

    A mark between two operations keeps the Model Compiler from fusing them, so a fused group is marked once, after its
    last operation.
    """
    base = BASE_PRECISIONS[parameters["precision"]]
    precisions = operation_precisions(model, parameters)
    index = index_graph(model)
    gelu_ends = {name: gelu[-1] for gelu in gelu_operations(model) for name in gelu}

    marks = {}
    for node in model.graph.node:
        # A Split has several outputs, which a mark cannot follow. It keeps its input's precision.
        if node.op_type == "Split":
            continue
        last = fused_group_end(index, node, gelu_ends)
        if precisions[last.name] == base:
            continue
        marks[last.name] = precisions[last.name]
        for reader in readers(index, last):
            reader_end = fused_group_end(index, reader, gelu_ends).name
            if precisions[reader_end] == base:
                marks[reader_end] = base

    return marks


def readers(index: GraphIndex, node: onnx.NodeProto) -> list[onnx.NodeProto]:
    """The operations that read a node's results, looking through Split."""
    found = []
    for output in node.output:
        for reader in index.users[output]:
            # A None reader is the graph output.
            if reader is not None:
                found.extend(readers(index, reader) if reader.op_type == "Split" else [reader])

    return found


def fused_group_end(index: GraphIndex, node: onnx.NodeProto, gelu_ends: dict[str, str]) -> onnx.NodeProto:
    """The last operation of the group the Model Compiler fuses a node into.

    The groups are a GELU, the Sqrt and Div of an instance normalization, and a Relu with the operation before it.
    """
    while True:
        following = [reader for reader in index.users[node.output[0]] if reader is not None]
        if gelu_ends.get(node.name, node.name) != node.name:
            node = next(reader for reader in following if gelu_ends.get(reader.name) == gelu_ends[node.name])
        elif len(following) == 1 and (node.op_type == "Sqrt" or following[0].op_type == "Relu"):
            (node,) = following
        else:
            return node


def gelu_operations(model: onnx.ModelProto) -> list[list[str]]:
    """The names of the operations of each GELU, in graph order."""
    index = index_graph(model)
    gelus = []
    for erf in (node for node in model.graph.node if node.op_type == "Erf"):
        gelu = [index.producer(erf.input[0], GELU_OPERATIONS[0]), erf]
        for op_type in GELU_OPERATIONS[2:]:
            gelu.append(index.sole_reader(gelu[-1], op_type))
        gelus.append([node.name for node in gelu])

    return gelus


def operation_regions(model: onnx.ModelProto) -> dict[str, str]:
    """The region of each operation, by name: the one with the longest start of its name."""
    readout = {node.name for node in readout_operations(model)}
    starts = {start: region for region, names in REGIONS.items() for start in names}
    regions = {}
    for node in model.graph.node:
        if node.name in readout:
            regions[node.name] = READOUT
            continue
        matching = [start for start in starts if node.name.startswith(start)]
        if not matching:
            raise ValueError(f"operation {node.name} belongs to no region")
        regions[node.name] = starts[max(matching, key=len)]

    return regions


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


def require_mixed_precision(quantized: Any, model: onnx.ModelProto, parameters: dict[str, Any]) -> None:
    """Fail when an operation runs at another precision than operation_precisions gives it, or when the quantized graph
    lost the names that show it.

    model is the unmarked graph. An operation the compiler fused from operations of both precisions may take either.
    """
    from afe.core.configs import QuantizationPrecision

    expected = operation_precisions(model, parameters)
    softmaxes, gelus, mismatches = 0, 0, []
    for operator, precision, sources in quantized_operations(quantized):
        softmaxes += operator == "SoftmaxOp" and precision == QuantizationPrecision.BFLOAT_16
        gelus += operator == "GeluOp"
        wanted = {QuantizationPrecision(expected[name]) for name in sources if name in expected}
        if wanted and precision not in wanted:
            mismatches.append(f"{operator} from {sorted(sources)}: {precision.value}")

    if mismatches:
        raise RuntimeError("operations did not quantize at their precision:\n" + "\n".join(mismatches))
    if softmaxes != READOUT_SOFTMAXES:
        raise RuntimeError(f"expected {READOUT_SOFTMAXES} BF16 softmaxes, found {softmaxes}")
    # An operation that lost its names, or a GELU the compiler did not fuse, would otherwise pass unchecked.
    if gelus != len(gelu_operations(model)):
        raise RuntimeError(f"expected {len(gelu_operations(model))} GELUs, found {gelus}")
