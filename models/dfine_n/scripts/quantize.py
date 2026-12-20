"""How D-FINE Nano is quantized: each build profile's component precisions, the Model Compiler configuration for
each precision, and the BF16 regions a mixed build profile marks in an otherwise INT8 backbone.

compile.py imports profile_parameters, quantization_config and apply_mixed_precision; no other stage imports this
module. It loads without the Model Compiler, so the build tests read it on a host.

Only W8A8 backbones calibrate. BF16-activation components, including every decoder, skip calibration: the W16A16
decoder keeps no INT8 lookup after surgery, so its BF16 activations need no ranges.
"""

from __future__ import annotations

import copy
import hashlib
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import onnx
from model_registry.model import load_model as load_metadata

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENTS = ("backbone", "decoder")
PRECISIONS = ("w16a16", "w8a8")
BF16_REGIONS = ("backbone", "nonconv", "outputs")
LAYOUT_OPS = {
    "Identity",
    "Reshape",
    "Transpose",
    "Flatten",
    "Slice",
    "Split",
    "Concat",
    "Squeeze",
    "Unsqueeze",
    "Tile",
    "Expand",
}


def calibrates(parameters):
    return "calibration_samples" in parameters


def profile_parameters(metadata, profile_id):
    """Each component's build parameters, as model.yaml declares them."""
    profiles = [profile for profile in metadata["build_profiles"] if profile["id"] == profile_id]
    if len(profiles) != 1:
        raise ValueError(f"model.yaml declares no build profile {profile_id!r}")
    parameters = {binding["id"]: binding["parameters"] for binding in profiles[0]["components"]}
    if list(parameters) != list(COMPONENTS):
        raise ValueError("Expected ordered backbone and decoder components")
    for name, value in parameters.items():
        if value.get("precision") not in PRECISIONS:
            raise ValueError(f"Unsupported {name} precision: {value.get('precision')!r}")
        if ("calibration_bins" in value) != calibrates(value):
            raise ValueError(f"The {name} declares calibration_bins and calibration_samples together or not at all")
        if calibrates(value) and any(
            type(value[key]) is not int or value[key] < 1 for key in ("calibration_bins", "calibration_samples")
        ):
            raise ValueError(f"Invalid {name} calibration parameters for {profile_id}")
    decoder = parameters["decoder"]
    if decoder["precision"] != "w16a16" or "bf16_regions" in decoder or calibrates(decoder):
        raise ValueError("Every profile keeps an uncalibrated W16A16 decoder without BF16 regions")
    regions = parameters["backbone"].get("bf16_regions")
    if regions is not None:
        validate_bf16_regions(regions)
        if parameters["backbone"]["precision"] != "w8a8":
            raise ValueError("BF16 regions apply to a W8A8 backbone")
    if (regions is not None) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"Build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")
    return parameters


def quantization_config(parameters) -> QuantizationParams:
    """The compiler's activation and weight formats for a component's precision."""
    from afe.apis.defines import (
        BiasCorrectionType,
        HistogramMSEMethod,
        QuantizationParams,
        SkipCalibration,
        bfloat16_scheme,
        quantization_scheme,
    )

    precision = parameters["precision"]
    calibration = (
        HistogramMSEMethod(int(parameters["calibration_bins"])) if calibrates(parameters) else SkipCalibration()
    )
    int8_weights = quantization_scheme(asymmetric=False, per_channel=True, bits=8)
    if precision == "w8a8":
        if not calibrates(parameters):
            raise ValueError("a W8A8 component must declare calibration_bins and calibration_samples")
        return QuantizationParams(
            calibration_method=calibration,
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=int8_weights,
            # The measured Nano INT8 policy.
            biascorr_type=BiasCorrectionType.REGULAR,
        )
    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=calibration,
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
        )
    raise ValueError(f"Unsupported precision: {precision!r}")


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return a copy of the backbone with the profile's BF16 regions marked, or the backbone itself without regions.

    The marks are AFE-only annotations that ONNX Runtime cannot run.
    """
    regions = profile_parameters(load_metadata(MODEL_DIR), profile_id)["backbone"].get("bf16_regions")
    if regions is None:
        return model
    marked = copy.deepcopy(model)
    precision_map = region_precision_map(marked, regions)
    annotate_backbone(marked, precision_map)
    logging.info("Backbone precision map: %s", dict(Counter(precision_map["nodes"].values())))
    return marked


def validate_bf16_regions(regions):
    if (
        not isinstance(regions, list)
        or not regions
        or not all(isinstance(region, str) for region in regions)
        or len(regions) != len(set(regions))
        or not set(regions) <= set(BF16_REGIONS)
    ):
        raise ValueError(f"Expected distinct BF16 regions from {BF16_REGIONS}")


def graph_sha256(model):
    return hashlib.sha256(model.SerializeToString()).hexdigest()


def region_precision_map(model, regions):
    """Freeze a compact mixed policy onto the exact prepared graph, as RF-DETR does.

    ``backbone`` is the HGNet feature extractor, not the encoder neck/projections.
    ``nonconv`` keeps other floating operations BF16, matching the INC screening
    domain. ``outputs`` also promotes numerical producers behind terminal views;
    marking only a terminal Concat does not establish its inputs' precision.
    """
    validate_bf16_regions(regions)
    names = [node.name for node in model.graph.node]
    if not all(names) or len(names) != len(set(names)):
        raise ValueError("Expected unique named operations in the prepared backbone")
    floats = {
        value.name
        for value in (*model.graph.input, *model.graph.output, *model.graph.value_info)
        if value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    }
    nodes = {
        node.name: "int8"
        for node in model.graph.node
        if node.op_type != "Constant" and (node.op_type == "Conv" or any(v in floats for v in node.output))
    }
    resolved = set()
    for node in model.graph.node:
        if node.name not in nodes:
            continue
        matches = set()
        if "/backbone/" in node.name:
            matches.add("backbone")
        if node.op_type != "Conv":
            matches.add("nonconv")
        if matches.intersection(regions):
            resolved.update(matches.intersection(regions))
            nodes[node.name] = "bfloat16"
    if "outputs" in regions:
        producers = {value: node for node in model.graph.node for value in node.output}
        pending, visited = [value.name for value in model.graph.output], set()
        while pending:
            node = producers.get(pending.pop())
            if node is None or node.name in visited:
                continue
            visited.add(node.name)
            if node.name in nodes:
                nodes[node.name] = "bfloat16"
                resolved.add("outputs")
            if node.op_type in LAYOUT_OPS:
                pending.extend(node.input if node.op_type == "Concat" else node.input[:1])
    if resolved != set(regions):
        raise ValueError(f"BF16 regions did not resolve: {sorted(set(regions) - resolved)}")
    if set(nodes.values()) != {"int8", "bfloat16"}:
        raise ValueError("BF16 regions must retain mixed arithmetic")
    return {"graph_sha256": graph_sha256(model), "nodes": nodes}


def annotate_backbone(model, precision_map):
    """Apply a frozen INC map, in place, to exactly the graph it was selected for, using the bundled exporter."""
    if (
        not isinstance(precision_map, dict)
        or set(precision_map) != {"graph_sha256", "nodes"}
        or precision_map["graph_sha256"] != graph_sha256(model)
        or not isinstance(precision_map["nodes"], dict)
        or not precision_map["nodes"]
        or not all(isinstance(value, str) for value in precision_map["nodes"].values())
        or set(precision_map["nodes"].values()) != {"int8", "bfloat16"}
    ):
        raise ValueError("Expected a mixed INC precision map bound to this prepared backbone")
    names = [node.name for node in model.graph.node]
    if len(names) != len(set(names)) or not set(precision_map["nodes"]) <= set(names):
        raise ValueError("INC precision map has unknown or ambiguous operation names")
    from neural_compressor.annotate_precision import annotate_graph

    # The bundled exporter groups fused chains but rebuilds the graph without value_info.
    # Replace only nodes, retaining the original shapes, metadata and public contract.
    annotated = annotate_graph(model.graph, precision_map["nodes"])
    model.graph.ClearField("node")
    model.graph.node.extend(annotated.node)
    model.opset_import.append(onnx.helper.make_opsetid("ai.sima", 1))
    onnx.checker.check_model(model)
