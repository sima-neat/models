"""Checks of the conversion's source pin, the checkpoint it accepts, and the graph it publishes."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import onnx
import pytest
from model_registry.dependencies import onnx_opset_version
from model_registry.model import load_model as load_metadata

OPSET = onnx_opset_version()
MODEL_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


@pytest.fixture
def convert_helpers(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("utils.convert_helpers")


def test_source_must_be_the_pinned_file_set(converter: ModuleType) -> None:
    converter.validate_source(load_metadata(MODEL_DIR)["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="file set"):
        converter.validate_source(
            {
                "type": "file_set",
                "entrypoint": "model.safetensors",
                "files": [{"path": "model.safetensors"}, {"path": "config.json"}],
            }
        )


@pytest.mark.parametrize("case", ["valid", "architecture", "features"])
def test_config_must_name_the_converted_architecture(
    tmp_path: Path, converter: ModuleType, convert_helpers: ModuleType, case: str
) -> None:
    # timm's _qkvb variant of the same size has query, key and value biases, which surgery.py does not rebuild.
    architecture = converter.ARCHITECTURE + ("_qkvb" if case == "architecture" else "")
    features = converter.HIDDEN_SIZE * (2 if case == "features" else 1)
    (tmp_path / "config.json").write_text(json.dumps({"architecture": architecture, "num_features": features}))
    if case == "valid":
        convert_helpers.validate_config(tmp_path, converter.ARCHITECTURE, converter.HIDDEN_SIZE)
    else:
        with pytest.raises(ValueError, match="config.json declares"):
            convert_helpers.validate_config(tmp_path, converter.ARCHITECTURE, converter.HIDDEN_SIZE)


def test_converted_graph_is_surgerys_export_with_the_package_interface(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    """The conversion stage's real output: the graph surgery.py exports, with the opset, inputs and outputs it
    declares and no shape computation or control flow left."""
    surgery = load_script("surgery")
    model = onnx.load(converted, load_external_data=False)

    assert [(opset.domain, opset.version) for opset in model.opset_import] == [("", OPSET)]
    surgery.validate_export(converted, surgery.INPUTS, surgery.OUTPUTS, forbidden_ops=("Shape", "Size", "If", "Loop"))
