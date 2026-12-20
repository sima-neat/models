"""How Depth Anything V2 Small is quantized: the AFE configuration for each precision, and the BF16 regions a W8A8
build marks.

compile.py imports this module, and no other stage does. The w8a8_mixed build marks a copy of the converted graph
with batched attention projections, model_batched.onnx, so the converted graph stays unmarked for the fidelity check.

The regions keep normalization, residual adds and attention BF16, while the learned projections, the MLPs and the
depth head stay INT8. Each region is found from node names and operator types, and the search fails unless it finds
106 normalization and residual operations and 48 attention operations, so a changed export cannot silently mark the
wrong operations.
"""

from __future__ import annotations

import copy
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from onnx import helper, numpy_helper

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
COMPONENT_ID = "model"
BF16_REGIONS = ("normalization_residual", "attention")
LAYOUT = {"Reshape", "Transpose", "Slice", "Gather", "Concat", "Squeeze", "Identity"}


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for the model. Only INT8 activations calibrate."""
    from afe.apis.defines import (
        CalibrationMethod,
        QuantizationParams,
        SkipCalibration,
        bfloat16_scheme,
        quantization_scheme,
    )

    precision = parameters["precision"]
    if precision == "w8a8":
        return QuantizationParams(
            calibration_method=CalibrationMethod.from_str("mse"),
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            per_token_quant=False,
        )

    if precision == "w8a16":
        # BF16 activations preserve relative-depth accuracy; each token's activations get their own INT8 scale
        # before an INT8-weight operation.
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            per_token_quant=True,
        )

    if precision == "w16a16":
        return QuantizationParams(
            calibration_method=SkipCalibration(),
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
            per_token_quant=False,
        )

    raise ValueError(f"unsupported precision: {precision}")


def bf16_regions(profile_id: str, parameters: dict[str, Any]) -> list[str]:
    """Return the regions the build profile runs BF16, checking that they are distinct, known, on a W8A8 build, and
    that the profile's ID marks it mixed.

    compile.py calls it before reading any data, and apply_mixed_precision before marking.
    """
    regions = list(parameters.get("bf16_regions", []))
    if regions and parameters["precision"] != "w8a8":
        raise ValueError("BF16 regions require W8A8 base precision")
    if len(set(regions)) != len(regions) or set(regions) - set(BF16_REGIONS):
        raise ValueError(f"expected distinct BF16 regions from {BF16_REGIONS}, got {regions}")
    if bool(regions) != ("mixed" in profile_id.split("_")):
        raise ValueError("a build profile must have the mixed token exactly when it has BF16 regions")
    return regions


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the graph a build profile compiles: a copy with its declared BF16 regions marked, or the model unchanged
    when the profile declares none."""
    regions = bf16_regions(profile_id, component_parameters(MODEL_DIR, profile_id, COMPONENT_ID))
    if not regions:
        return model

    marked = copy.deepcopy(model)
    _annotate(marked, precision_marks(marked, regions))
    onnx.checker.check_model(marked)
    return marked


def regions(model: onnx.ModelProto) -> dict[str, set[str]]:
    """Keep LayerScale outside the BF16 regions so fusion preserves INT8 MLP projections."""
    selected = {name: set() for name in BF16_REGIONS}
    constants = {value.name: numpy_helper.to_array(value) for value in model.graph.initializer}
    for node in model.graph.node:
        normalization = "/norm" in node.name and (
            node.op_type in {"Div", "Mul"}
            or node.op_type == "Add"
            and any(name in constants and constants[name].shape == (384,) for name in node.input)
        )
        residual = (
            node.name.startswith("/blocks.")
            and node.name.count("/") == 2
            and node.name.rsplit("/", 1)[-1] in {"Add", "Add_1"}
        )
        if normalization or residual or node.name == "/Add_2":
            selected["normalization_residual"].add(node.name)
        # Only QK/PV products belong to BF16 attention. Unfused learned QKV/projection
        # MatMuls have constant weights and must keep the profile's INT8 precision.
        attention = node.op_type in {"Softmax", "Mul"} or (
            node.op_type == "MatMul" and not any(value in constants for value in node.input)
        )
        if "/attn/" in node.name and attention:
            selected["attention"].add(node.name)
    if {name: len(nodes) for name, nodes in selected.items()} != {"normalization_residual": 106, "attention": 48}:
        raise ValueError("unexpected Depth Anything V2 normalization, residual or attention graph")
    return selected


def precision_marks(model: onnx.ModelProto, names: list[str]) -> dict[str, str]:
    """Return the precision to annotate after each operation, by name: bfloat16 for the named regions' producers and
    int8 for their first compute readers outside each region."""
    if len(set(names)) != len(names) or set(names) - set(BF16_REGIONS):
        raise ValueError(f"expected distinct BF16 regions from {BF16_REGIONS}, got {names}")
    available = regions(model)
    selected = set().union(*(available[name] for name in names))
    users = defaultdict(list)
    for node in model.graph.node:
        for value in node.input:
            users[value].append(node)

    def readers(value):
        for node in users[value]:
            if node.op_type in LAYOUT and node.name not in selected:
                for output in node.output:
                    yield from readers(output)
            else:
                yield node

    marks = dict.fromkeys(selected, "bfloat16")
    for node in model.graph.node:
        if node.name in selected:
            for value in node.output:
                for reader in readers(value):
                    if reader.name not in selected:
                        marks[reader.name] = "int8"
    return marks


def _annotate(model: onnx.ModelProto, marks: dict[str, str]) -> None:
    """Annotate every output of each marked operation with its precision for AFE, in place."""
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in marks:
            for index, value in enumerate(list(node.output)):
                node.output[index] = value + "/unannotated"
                nodes.append(
                    helper.make_node(
                        "AnnotatePrecision",
                        [node.output[index]],
                        [value],
                        name=node.name + f"/AnnotatePrecision_{index}",
                        domain="ai.sima",
                        precision=marks[node.name],
                    )
                )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.opset_import.append(helper.make_opsetid("ai.sima", 1))
