"""Checks of the conversion's source pin and the ONNX it publishes."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def test_source_must_be_the_pinned_checkpoint(converter: ModuleType) -> None:
    model = load_metadata(ROOT / "models/superglue_outdoor")
    converter.validate_source(model["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="model.safetensors"):
        converter.validate_source({"uri": "hf://models/magic-leap-community/superglue_indoor@main/model.bin"})


def test_converted_graph_is_the_static_matcher_surgery_exports(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    surgery = load_script("surgery")
    model = onnx.load(converted)
    onnx.checker.check_model(model, full_check=True)

    def shapes(values):
        return {value.name: [d.dim_value for d in value.type.tensor_type.shape.dim] for value in values}

    assert converted.name == "model.onnx"
    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", onnx_opset_version())]
    assert list(shapes(model.graph.input).items()) == list(surgery.INPUTS.items())
    assert list(shapes(model.graph.output).items()) == list(surgery.OUTPUT.items())
    # validate_export also requires float32 values and every weight inside the file.
    surgery.validate_export(converted)
