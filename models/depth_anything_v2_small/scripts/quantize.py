"""How Depth Anything V2 Small is quantized: the AFE configuration for each precision, the BF16 regions a W8A8 build
marks, and the post-quantization check that verifies AFE kept the marked precisions.

compile.py imports this module, and no other stage does. The w8a8_mixed build marks a copy of the converted graph
with batched attention projections, model_batched.onnx, so the converted graph stays unmarked for the fidelity check.

The regions keep normalization, residual adds and attention BF16, while the learned projections, the MLPs and the
depth head stay INT8. Each region is found from node names and operator types, and the search fails unless it finds
106 normalization and residual operations and 48 attention operations, so a changed export cannot silently mark the
wrong operations.
"""

from __future__ import annotations

import copy
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from onnx import numpy_helper
from utils.compile_helpers import annotate_precisions, boundary_precision_marks

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

LOG = logging.getLogger("depth_anything_v2_small.quantize")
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
        # BF16 activations preserve relative-depth accuracy, and each token's activations get their own INT8 scale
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
    annotate_precisions(marked, precision_marks(marked, regions))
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
    return boundary_precision_marks(model, selected, LAYOUT)


def require_mixed_precision(quantized: Any, marks: dict[str, str], region_sources: dict[str, set[str]]) -> None:
    """Fail when AFE quantized a marked operation at another precision, or kept no operation of a region BF16.

    Each quantized operation is matched to the marks of the source operations it names. One AFE fused from sources
    on both sides of a region boundary may take either precision; one with sources on one side must take that side's
    precision. Operations without a precision of their own, such as layout operations, are not checked.
    """
    from afe.core.configs import QuantizationPrecision

    matched, kept_bf16, mismatches = Counter(), set(), []
    for node in quantized._net.iter_nodes_recursive():
        config = getattr(node.ir, "quant_config", None)
        precision = getattr(getattr(config, "quantization_precision", None), "value", None)
        if not isinstance(precision, QuantizationPrecision):
            continue

        sources = set(node.source_node_names or ())
        marked = {QuantizationPrecision(marks[name]) for name in sources if name in marks}
        if not marked:
            continue
        if precision not in marked:
            mismatches.append(
                f"{node.name} ({type(node.ir.operation).__name__}): {precision.value}, "
                f"expected {sorted(item.value for item in marked)} from {node.source_node_names}"
            )
            continue

        matched[precision.value] += 1
        # Only an operation whose marked sources are all BF16 shows that its region stayed BF16.
        if marked == {QuantizationPrecision.BFLOAT_16}:
            kept_bf16.update(region for region, names in region_sources.items() if sources & names)

    if mismatches:
        raise RuntimeError("Operations did not quantize at their marked precision:\n" + "\n".join(mismatches))

    # A region whose operations AFE renamed or lowered without naming their sources would otherwise pass unchecked.
    missing = sorted(set(region_sources) - kept_bf16)
    if missing:
        raise RuntimeError(f"no quantized operation of BF16 regions {missing} kept BF16: {dict(matched)}")

    LOG.info("Quantized operations matched to precision marks: %s", dict(matched))
