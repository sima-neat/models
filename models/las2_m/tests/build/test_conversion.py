"""Checks of the conversion's source pin, its parity check and the ONNX it publishes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model import conversion_outputs


@pytest.fixture
def converter(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("convert")


def test_source_must_be_the_pinned_checkpoint(converter: ModuleType, declared_source: dict[str, Any]) -> None:
    converter.validate_source(declared_source)
    with pytest.raises(ValueError, match="LAS2_M.pth"):
        converter.validate_source({"uri": "hf://models/tomtomtommi/LiteAnyStereoV2@main/LAS2_S.pth"})


def test_disparity_comparison_rejects_shape_nan_and_excess_error(converter: ModuleType) -> None:
    expected = np.random.RandomState(0).uniform(0, 192, (1, 1, 352, 640)).astype(np.float32)

    assert converter.compare_disparity(expected, expected + 0.004, 0.01) == pytest.approx(0.004, abs=1e-4)
    for actual in (expected + 0.02, expected[:, :, 1:], np.full_like(expected, np.nan)):
        with pytest.raises(ValueError):
            converter.compare_disparity(expected, actual, 0.01)


def test_synthetic_frame_shifts_the_right_view_by_one_disparity(converter: ModuleType) -> None:
    stereo = converter.synthetic_frame(123, 352, 640, 192)
    left, right = stereo[:, :, :352], stereo[:, :, 352:]

    assert stereo.shape == (1, 3, 704, 640)
    assert sum(np.array_equal(np.roll(left, -shift, axis=3), right) for shift in range(1, 192)) == 1


def test_centred_readout_equals_upstreams_unfold_readout(load_script: Callable[[str], ModuleType]) -> None:
    torch = pytest.importorskip("torch")
    from torch.nn import functional

    generator = torch.Generator().manual_seed(0)
    prob = torch.randn(1, 48, 6, 7, generator=generator).mul(3).softmax(1)
    weights = torch.randn(1, 9, 24, 28, generator=generator).softmax(1)
    disparity = (prob * torch.arange(48.0).view(1, 48, 1, 1)).sum(1, keepdim=True) * 4
    neighbours = functional.unfold(disparity, 3, padding=1).reshape(1, 9, 6, 7)
    expected = (functional.interpolate(neighbours, scale_factor=4, mode="nearest") * weights).sum(1, keepdim=True)

    actual = load_script("surgery").centred_readout(prob, weights)

    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=2e-4)


@pytest.mark.parametrize("width", [640, 960, 1280])
def test_converted_graphs_keep_the_stacked_interface_and_the_supported_operators(
    converted: Path, load_script: Callable[[str], ModuleType], width: int
) -> None:
    pytest.importorskip("onnx")
    from model_utils.onnx_graph import validate_export

    surgery = load_script("surgery")
    # The fixture is the first graph conversion.outputs declares. The others lie beside it.
    model = validate_export(
        converted.with_name(surgery.graph_name(width)),
        {"stereo": [1, 3, 704, width]},
        {"disparity": [1, 1, 352, width]},
        forbidden_ops=surgery.FORBIDDEN_OPS,
    )

    # quantize.py marks the read-out from these two softmaxes on.
    assert sum(node.op_type == "Softmax" for node in model.graph.node) == 2


def test_the_conversion_declares_a_graph_for_every_width(load_script: Callable[[str], ModuleType]) -> None:
    surgery, widths = load_script("surgery"), load_script("scene_flow").WIDTHS
    model_dir = Path(__file__).resolve().parents[2]

    # compile.py receives the graphs in this order.
    assert conversion_outputs(model_dir) == [surgery.graph_name(width) for width in widths]
