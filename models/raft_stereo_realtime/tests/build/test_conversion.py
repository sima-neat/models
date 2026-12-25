"""Checks of the conversion's source pin and the ONNX it publishes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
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


def test_normalize_joins_the_views_and_applies_the_imagenet_mean_and_std(converter: ModuleType) -> None:
    left = np.zeros((540, 960, 3), np.float32)
    right = np.full((540, 960, 3), 255, np.float32)

    frame = converter.normalize(left, right, converter.MEAN, converter.STD)

    assert frame.shape == (1, 3, 540, 1920) and frame.dtype == np.float32
    np.testing.assert_allclose(frame[0, :, 0, 0], -converter.MEAN / converter.STD, rtol=1e-6)
    np.testing.assert_allclose(frame[0, :, 0, 960], (1 - converter.MEAN) / converter.STD, rtol=1e-6)


def test_disparity_comparison_rejects_shape_nan_and_excess_error(converter: ModuleType) -> None:
    expected = np.random.RandomState(0).uniform(0, 192, (1, 1, 540, 960)).astype(np.float32)

    assert converter.compare_disparity(expected, expected + 0.004, converter.TOLERANCE_PIXELS) == pytest.approx(
        0.004, abs=1e-4
    )
    with pytest.raises(ValueError, match="differs from PyTorch by 0.02"):
        converter.compare_disparity(expected, expected + 0.02, converter.TOLERANCE_PIXELS)
    with pytest.raises(ValueError, match="non-finite"):
        converter.compare_disparity(expected, np.full_like(expected, np.nan), converter.TOLERANCE_PIXELS)
    with pytest.raises(ValueError, match="Unexpected"):
        converter.compare_disparity(expected, expected[:, :, :-1], converter.TOLERANCE_PIXELS)


def test_synthetic_pair_shifts_the_right_view_by_a_disparity_growing_down_the_image(converter: ModuleType) -> None:
    pytest.importorskip("torch")
    left, right = converter.stereo_pair(123, converter.HEIGHT, converter.WIDTH)

    assert left.shape == right.shape == (540, 960, 3)
    # Row r of the right view samples the left view's texture d = 8 + 40 r / 540 columns further right.
    for row, disparity in ((0, 8), (270, 28)):
        np.testing.assert_allclose(right[row, :100], left[row, disparity : disparity + 100], atol=1e-3)
    assert np.array_equal(converter.stereo_pair(123, converter.HEIGHT, converter.WIDTH)[1], right)


def test_converted_graph_is_the_static_stereo_export_with_mla_operators(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    """The conversion stage's real output: validate_export checks the shared opset, the stereo input and disparity
    output with their shapes, the operators the rewrites remove, that no iteration was folded into constants, and that
    the file holds every tensor."""
    pytest.importorskip("onnx")
    surgery = load_script("surgery")

    # The network's 9.87 M weights, without BatchNorm's counters, and the constants the rewrites add.
    load_script("utils.surgery_helpers").validate_export(
        converted, surgery.INTERFACE, surgery.FORBIDDEN_OPS, max_constants=9_874_976 + surgery.EXTRA_CONSTANTS
    )

    assert converted.name == "model.onnx"
