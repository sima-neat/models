"""Checks of the compile recipe: the build profile it reads, its quantization, its MPK audit, and its output."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import pytest
from model_registry.model import load_model, mpk_filename

PROFILE_ID = "w16a16"
# The lowest cosine each quantized output keeps with its ONNX on the recipe's synthetic input. Model Compiler
# 3.0.1.0's w16a16 build kept 0.999996 for pillar_features and cls, 0.99994 for box and 0.9998 for dir.
MIN_COSINE = {"pillar_features": 0.9999, "cls": 0.9999, "box": 0.999, "dir": 0.999}


@pytest.fixture
def recipe(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("compile")


def test_recipe_reads_each_components_parameters(recipe: ModuleType) -> None:
    parameters = recipe._component_parameters(load_model(recipe.MODEL_DIR), PROFILE_ID)

    assert parameters == {"pfn": {"precision": "w16a16"}, "backbone": {"precision": "w16a16"}}


def test_recipe_rejects_an_undeclared_build_profile(recipe: ModuleType) -> None:
    with pytest.raises(ValueError, match="no build profile 'w8a8'"):
        recipe._component_parameters(load_model(recipe.MODEL_DIR), "w8a8")


def test_w16a16_skips_calibration_with_bf16_weights_and_activations(recipe: ModuleType) -> None:
    defines = sys.modules["afe.apis.defines"]
    if not isinstance(defines, MagicMock):
        pytest.skip("the Model Compiler is installed; the test reads the stand-in's calls")

    quantization = recipe._quantization({"precision": "w16a16"})

    assert quantization is defines.QuantizationParams.return_value
    assert defines.QuantizationParams.call_args.kwargs == {
        "calibration_method": defines.SkipCalibration.return_value,
        "activation_quantization_scheme": defines.bfloat16_scheme.return_value,
        "weight_quantization_scheme": defines.bfloat16_scheme.return_value,
    }
    with pytest.raises(ValueError, match="unsupported precision: w8a8"):
        recipe._quantization({"precision": "w8a8"})


def _manifest(recipe: ModuleType, component_id: str, case: str) -> dict[str, Any]:
    contract = recipe.COMPONENT_INTERFACES[component_id]
    outputs = list(contract["outputs"])
    plugins = [
        {"sequence": 1, "processor": "EV74", "output_nodes": [{"size": 1}]},
        {"sequence": 2, "processor": "MLA", "output_nodes": [{"size": 1}]},
        {"sequence": 3, "processor": "EV74", "output_nodes": [{"size": size} for size in outputs]},
    ]
    if case == "host":
        plugins.append({"sequence": 4, "processor": "A65", "output_nodes": [{"size": size} for size in outputs]})
    elif case == "outputs":
        plugins[-1]["output_nodes"][0]["size"] += 2
    inputs = [{"name": name, "size": size} for name, size in contract["inputs"].items()]
    if case == "inputs":
        inputs[0]["size"] //= 2
    return {"input_nodes": inputs, "plugins": plugins}


@pytest.mark.parametrize("component_id", ["pfn", "backbone"])
@pytest.mark.parametrize("case", ["valid", "host", "outputs", "inputs"])
def test_audit_requires_one_mla_segment_and_the_float32_interface(
    tmp_path: Path, recipe: ModuleType, write_mpk: Callable[..., Path], component_id: str, case: str
) -> None:
    archive = write_mpk(tmp_path / "component_mpk.tar.gz", _manifest(recipe, component_id, case))

    if case == "valid":
        audit = recipe.audit_mpk(archive, component_id)
        assert audit["output_sizes"] == recipe.COMPONENT_INTERFACES[component_id]["outputs"]
        return
    with pytest.raises(RuntimeError, match=component_id):
        recipe.audit_mpk(archive, component_id)


def test_interface_sizes_match_the_application_tensors(recipe: ModuleType) -> None:
    interfaces = recipe.COMPONENT_INTERFACES

    # 12,000 pillars of 32 points with 10 values, then 64 features per pillar, as float32.
    assert interfaces["pfn"] == {"inputs": {"pillars": 15_360_000}, "outputs": [3_072_000]}
    # The 496x432 canvas of 64 features, then the class, box and direction heads on the 248x216 grid.
    assert interfaces["backbone"] == {"inputs": {"bev": 54_853_632}, "outputs": [3_856_896, 8_999_424, 2_571_264]}


def test_compiled_build_holds_one_named_mpk_per_component(compiled: Path, build_profile: str, model_dir: Path) -> None:
    model = load_model(model_dir)
    outputs = json.loads((compiled / "compile-outputs.json").read_text(encoding="utf-8"))

    assert [item["component_id"] for item in outputs["outputs"]] == ["pfn", "backbone"]
    for item in outputs["outputs"]:
        expected = f"{item['component_id']}/{mpk_filename(model, build_profile, item['component_id'])}"
        assert item["mpk_path"] == expected
        assert (compiled / item["mpk_path"]).is_file()


def test_compiled_graphs_keep_their_onnx_outputs(compiled: Path) -> None:
    report = json.loads((compiled / "compile-report.json").read_text(encoding="utf-8"))

    cosines = {
        output: metrics["cosine_similarity"]
        for component in report["components"].values()
        for output, metrics in component["quantized_verification"].items()
    }
    assert set(cosines) == set(MIN_COSINE)
    for output, cosine in cosines.items():
        assert cosine >= MIN_COSINE[output], output
