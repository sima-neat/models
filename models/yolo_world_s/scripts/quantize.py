"""How YOLO-World S is quantized: the AFE configuration of each component, and the detector's BF16 region.

compile.py imports this module, and no other stage does. The CLIP text encoder runs BF16 without calibration. The
detector runs INT8, except the projection_attention region its build profile declares, which apply_mixed_precision
marks BF16 on a copy of the converted detector graph:

- the three class-projection convolutions that embed image features for matching with the prompts,
- the operations between those embeddings and the class probability outputs,
- the attention blocks that read the text embeddings, except their projection convolutions,
- every operation that writes a detector output.

The marked copy also annotates the text_embeddings input BF16, the precision the text encoder hands over, and
marks the first operations that read the region or the text embeddings INT8, so the region ends there.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import onnx
from model_utils.compile import component_parameters
from utils.compile_helpers import annotate_precision, graph_ancestors

if TYPE_CHECKING:
    from afe.apis.defines import QuantizationParams

MODEL_DIR = Path(__file__).resolve().parents[1]
# The component apply_mixed_precision marks. The text encoder declares no regions.
COMPONENT_ID = "detector"
TEXT_COMPONENT_ID = "text_encoder"
BF16_REGIONS = ("projection_attention",)
# The BF16 prompt vectors handed from the text encoder into the detector.
BF16_INPUTS = ("text_embeddings",)


def quantization_config(parameters: dict[str, Any]) -> QuantizationParams:
    """The compiler's activation and weight formats for one component. Only the INT8 detector calibrates."""
    from afe.apis.defines import (
        HistogramMSEMethod,
        MinMaxMethod,
        QuantizationParams,
        RequantizationMode,
        SkipCalibration,
        bfloat16_scheme,
        quantization_scheme,
    )

    precision = parameters["precision"]
    if precision == "w16a16":
        # The text encoder: BF16 needs no calibration.
        return QuantizationParams(
            activation_quantization_scheme=bfloat16_scheme(),
            weight_quantization_scheme=bfloat16_scheme(),
            calibration_method=SkipCalibration(),
            requantization_mode=RequantizationMode.sima,
            per_token_quant=False,
        )

    if precision == "w8a8":
        method = parameters["calibration_method"]
        if method not in {"mse", "minmax"}:
            raise ValueError(f"unsupported calibration method: {method}")

        return QuantizationParams(
            activation_quantization_scheme=quantization_scheme(asymmetric=True, per_channel=False, bits=8),
            weight_quantization_scheme=quantization_scheme(asymmetric=False, per_channel=True, bits=8),
            calibration_method=HistogramMSEMethod(num_bins=2048) if method == "mse" else MinMaxMethod(),
            requantization_mode=RequantizationMode.sima,
            per_token_quant=False,
        )

    raise ValueError(f"unsupported precision: {precision}")


def apply_mixed_precision(model: onnx.ModelProto, profile_id: str) -> onnx.ModelProto:
    """Return the detector graph a build profile compiles, with its declared BF16 regions marked on a copy."""
    selected = _bf16_regions(
        profile_id,
        component_parameters(MODEL_DIR, profile_id, TEXT_COMPONENT_ID),
        component_parameters(MODEL_DIR, profile_id, COMPONENT_ID),
    )
    if not selected:
        return model

    available = regions(model)
    marked = copy.deepcopy(model)
    annotate_precision(marked, set().union(*(available[name] for name in selected)), bf16_inputs=BF16_INPUTS)
    onnx.checker.check_model(marked)

    return marked


def _bf16_regions(profile_id: str, text_parameters: dict[str, Any], parameters: dict[str, Any]) -> list[str]:
    """Return the detector regions the build profile runs BF16, checking that its ID marks it mixed."""
    if "bf16_regions" in text_parameters:
        raise ValueError("only the detector declares bf16_regions")

    selected = list(parameters.get("bf16_regions", []))
    if selected and (parameters["precision"] != "w8a8" or len(set(selected)) != len(selected)):
        raise ValueError(f"bf16_regions must name distinct regions of a W8A8 detector: {selected}")

    unknown = sorted(set(selected) - set(BF16_REGIONS))
    if unknown:
        raise ValueError(f"unknown BF16 regions: {unknown}; choose projection_attention")

    if bool(selected) != ("mixed" in profile_id.split("_")):
        raise ValueError(f"build profile {profile_id!r} must have the mixed token exactly when it has bf16_regions")

    return selected


def regions(model: onnx.ModelProto) -> dict[str, set[str]]:
    """The names of the operations in each BF16 region of the converted detector graph."""
    names = {node.name: node for node in model.graph.node}
    projections = {f"/cls_preds.{i}/cls_preds.{i}.2/Conv" for i in range(3)}
    if not projections <= names.keys():
        raise ValueError("expected the three YOLO-World class projection convolutions")

    embeddings = {value for name in projections for value in names[name].output}
    # The class probability outputs follow the three box outputs.
    matching = graph_ancestors(model, [value.name for value in model.graph.output][3:], embeddings)
    attention = {
        node.name for node in model.graph.node if "/attn_block/" in node.name and "/project_conv/" not in node.name
    }

    output_names = {output.name for output in model.graph.output}
    outputs = {node.name for node in model.graph.node if output_names.intersection(node.output)}

    return {"projection_attention": projections | matching | attention | outputs}
