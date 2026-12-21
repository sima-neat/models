"""Checks of the conversion's source pin and the ONNX it publishes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
from model_registry.model import load_model as load_metadata

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def test_source_must_be_the_pinned_realtime_checkpoint(converter: ModuleType) -> None:
    model = load_metadata(ROOT / "models/raft_stereo_realtime")
    converter.validate_source(model["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="raftstereo-realtime.pth"):
        converter.validate_source(
            {
                "type": "file",
                "uri": "hf://models/shriarul5273/RAFT-Stereo@97526bde05a11452d25cce032ccb1ad030bb775e/raftstereo-sceneflow.pth",
            }
        )


def test_unwrap_drops_the_data_parallel_prefix_from_every_tensor(load_script: Callable[[str], ModuleType]) -> None:
    surgery = load_script("surgery")

    assert surgery.unwrap({"module.cnet.conv1.weight": 1, "module.conv2.1.bias": 2}) == {
        "cnet.conv1.weight": 1,
        "conv2.1.bias": 2,
    }
    # A checkpoint saved without the wrapper, or an empty one, is not the pinned realtime checkpoint.
    with pytest.raises(ValueError, match="under 'module.'"):
        surgery.unwrap({"module.cnet.conv1.weight": 1, "conv2.1.bias": 2})
    with pytest.raises(ValueError, match="under 'module.'"):
        surgery.unwrap({})


def test_converted_graph_is_the_static_stereo_export_with_mla_operators(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    """The conversion stage's real output: validate_export checks the shared opset, the stereo input and disparity
    output with their shapes, the operators the rewrites remove, that no iteration was folded into constants, and that
    the file holds every tensor."""
    pytest.importorskip("onnx")
    surgery = load_script("surgery")

    # The network's 9.87 M weights, without BatchNorm's counters, and the constants the rewrites add.
    surgery.validate_export(converted, max_constants=9_874_976 + surgery.EXTRA_CONSTANTS)

    assert converted.name == "model.onnx"
