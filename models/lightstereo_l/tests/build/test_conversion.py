"""Checks of the conversion's source pin and the ONNX it publishes."""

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


def test_source_must_be_the_pinned_scene_flow_checkpoint(converter: ModuleType) -> None:
    model = load_metadata(ROOT / "models/lightstereo_l")
    converter.validate_source(model["conversion"]["default"]["source"])
    with pytest.raises(ValueError, match="LightStereo-L-SceneFlow.ckpt"):
        converter.validate_source(
            {"uri": "hf://models/XiandaGuo/OpenStereo@main/checkpoint/LightStereo/LightStereo-L-KITTI.ckpt"}
        )


def test_disparity_comparison_rejects_shape_nan_and_excess_error(converter: ModuleType) -> None:
    expected = np.random.RandomState(0).uniform(0, 192, (1, 1, 540, 960)).astype(np.float32)

    assert converter.compare_disparity(expected, expected + 0.004, converter.TOLERANCE_PIXELS) == pytest.approx(
        0.004, abs=1e-5
    )
    with pytest.raises(ValueError, match="differs from PyTorch by 0.02"):
        converter.compare_disparity(expected, expected + 0.02, converter.TOLERANCE_PIXELS)
    with pytest.raises(ValueError, match="non-finite"):
        converter.compare_disparity(expected, np.full_like(expected, np.nan), converter.TOLERANCE_PIXELS)
    with pytest.raises(ValueError, match="Unexpected"):
        converter.compare_disparity(expected, expected[:, :, :-1], converter.TOLERANCE_PIXELS)


def test_synthetic_frame_shifts_the_right_view_by_a_seeded_disparity(converter: ModuleType) -> None:
    stereo = converter.synthetic_frame(123, converter.HEIGHT, converter.WIDTH, converter.MAX_DISP)
    left, right = stereo[..., :960], stereo[..., 960:]

    shifts = [d for d in range(converter.MAX_DISP) if np.array_equal(np.roll(left, -d, axis=3), right)]
    assert stereo.shape == (1, 3, 540, 1920)
    # Exactly one shift in 1..191 maps the left view onto the right, and the same seed gives the same frame.
    assert len(shifts) == 1 and 1 <= shifts[0] < 192
    assert np.array_equal(converter.synthetic_frame(123, converter.HEIGHT, converter.WIDTH, converter.MAX_DISP), stereo)


def test_converted_graph_is_the_side_by_side_export_without_index_arithmetic(
    converted: Path, load_script: Callable[[str], ModuleType]
) -> None:
    """The conversion stage's real output: validate_export checks the shared opset, the stereo input and disparity
    output with their shapes, the operators the rewrites remove, and that the file holds every tensor."""
    pytest.importorskip("onnx")
    from model_utils.onnx_graph import validate_export

    surgery = load_script("surgery")
    validate_export(
        converted,
        {surgery.INPUT: surgery.INTERFACE[surgery.INPUT]},
        {surgery.OUTPUT: surgery.INTERFACE[surgery.OUTPUT]},
        forbidden_ops=surgery.FORBIDDEN_OPS,
    )

    assert converted.name == "model.onnx"
