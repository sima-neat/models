"""Checks of the conversion's source pin and the ONNX it publishes."""

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
from model_registry.model import load_model as load_metadata

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def test_source_must_be_the_pinned_scene_flow_checkpoint(converter: ModuleType) -> None:
    model = load_metadata(ROOT / "models/lightstereo_m")
    converter.validate_source(model["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="LightStereo-M-SceneFlow.ckpt"):
        converter.validate_source(
            {"uri": "hf://models/XiandaGuo/OpenStereo@main/checkpoint/LightStereo/LightStereo-M-KITTI.ckpt"}
        )


def test_converted_graph_is_the_side_by_side_export_without_index_arithmetic(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    """The conversion stage's real output: validate_export checks the shared opset, the stereo input and disparity
    output with their shapes, the operators the rewrites remove, and that the file holds every tensor."""
    pytest.importorskip("onnx")
    surgery = load_script("surgery")

    surgery.validate_export(converted)

    assert converted.name == "model.onnx"
