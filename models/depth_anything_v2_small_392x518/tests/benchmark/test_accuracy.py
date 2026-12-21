from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def _depth(rng: np.random.Generator) -> np.ndarray:
    depth = rng.uniform(0.5, 9.5, (48, 64)).astype(np.float32)
    depth[:4] = 0.0  # Rows the sensor did not measure.
    return depth


def test_a_scaled_and_shifted_inverse_depth_scores_perfectly(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    depth = _depth(np.random.default_rng(0))
    # Relative disparity at the ground truth's resolution, any scale and shift, with junk where depth is missing.
    disparity = np.where(depth > 0, 3.0 / np.maximum(depth.astype(np.float64), 1e-6) + 0.7, 123.0)

    abs_rel, delta1 = accuracy.score(disparity, depth)

    assert abs_rel == pytest.approx(0.0, abs=1e-9)
    assert delta1 == 1.0


def test_score_caps_predictions_at_ten_metres_and_counts_delta1_per_pixel(
    load_script: Callable[[str], ModuleType],
) -> None:
    accuracy = load_script("accuracy")
    depth = np.full((10, 10), 2.0, np.float32)
    depth[:, 5:] = 4.0
    # A constant prediction aligns to the mean inverse depth, (1/2 + 1/4) / 2, so every pixel predicts 8/3 m.
    abs_rel, delta1 = accuracy.score(np.ones((10, 10)), depth)

    predicted = 8 / 3
    assert abs_rel == pytest.approx((abs(predicted - 2) / 2 + abs(predicted - 4) / 4) / 2)
    # 8/3 is within 1.25x of neither 2 nor 4.
    assert delta1 == 0.0


def test_score_caps_a_far_prediction_at_ten_metres(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    # Inverse depth 1/10, 1/10, 1/2 at disparity 0, 1, 2 fits s = 1/5, t = 1/30: inverse depths 1/30, 7/30, 13/30.
    # The first pixel predicts 30 m before the cap and 10 m after it.
    abs_rel, delta1 = accuracy.score(np.array([[0.0, 1.0, 2.0]]), np.array([[10.0, 10.0, 2.0]], np.float32))

    assert abs_rel == pytest.approx((0 + (10 - 30 / 7) / 10 + (30 / 13 - 2) / 2) / 3)
    # 10 m against 10 m and 30/13 m against 2 m are within 1.25x; 30/7 m against 10 m is not.
    assert delta1 == pytest.approx(2 / 3)


def test_resize_align_corners_keeps_the_corners(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    image = np.arange(12, dtype=np.float64).reshape(3, 4)

    resized = accuracy.resize_align_corners(image, 5, 7)

    assert resized.shape == (5, 7)
    assert [resized[0, 0], resized[0, -1], resized[-1, 0], resized[-1, -1]] == [0, 3, 8, 11]
    # The centre samples source row 1.0 and column 1.5: 1 * 4 + 1.5.
    assert resized[2, 3] == pytest.approx(5.5)


def test_score_rejects_ground_truth_without_depth(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")

    with pytest.raises(ValueError, match="no valid depth"):
        accuracy.score(np.ones((4, 4)), np.zeros((4, 4), np.float32))
    with pytest.raises(ValueError, match="finite"):
        accuracy.score(np.full((4, 4), np.nan), np.ones((4, 4)))


def test_decode_drops_singleton_dimensions_and_keeps_the_pixel_order(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    height, width = accuracy.HEIGHT, accuracy.WIDTH
    disparity = np.arange(height * width, dtype=np.float32).reshape(height, width)

    for shape in [(1, height, width), (1, height, width, 1), (height, width)]:
        decoded = accuracy.decode([disparity.reshape(shape)])
        assert decoded.shape == (height, width)
        np.testing.assert_array_equal(decoded, disparity)


def test_decode_rejects_a_transposed_or_non_finite_map(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    height, width = accuracy.HEIGHT, accuracy.WIDTH

    # Same element count as the model's map, so a reshape would have scrambled it silently.
    with pytest.raises(ValueError, match=f"{height}x{width}"):
        accuracy.decode([np.ones((1, width, height), np.float32)])
    with pytest.raises(ValueError, match="finite"):
        accuracy.decode([np.full((height, width), np.inf, np.float32)])
    with pytest.raises(ValueError, match="one output"):
        accuracy.decode([np.ones((height, width)), np.ones((height, width))])


def test_mpk_argument_names_exactly_the_model_component(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")

    assert accuracy.parse_mpks(["model=/data/depth_mpk.tar.gz"]) == Path("/data/depth_mpk.tar.gz")
    with pytest.raises(SystemExit, match="exactly model=<path>"):
        accuracy.parse_mpks(["backbone=/data/depth_mpk.tar.gz"])
    with pytest.raises(SystemExit, match="exactly model=<path>"):
        accuracy.parse_mpks(["model=first.tar.gz", "model=second.tar.gz"])


def test_fp32_baseline_requires_the_whole_test_split(
    load_script: Callable[[str], ModuleType], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = load_script("fp32_baseline_accuracy")
    monkeypatch.setattr(baseline.accuracy, "FRAMES", 2)
    (tmp_path / "test").mkdir()
    (tmp_path / "test/rgb_0001.jpg").touch()

    with pytest.raises(SystemExit):
        baseline.main(["--onnx", "model.onnx", "--dataset", f"nyu-depth-v2-val={tmp_path}", "--output", "out.json"])


def test_fp32_baseline_feeds_nchw_and_scores_the_aligned_prediction(
    load_script: Callable[[str], ModuleType], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = load_script("fp32_baseline_accuracy")
    scoring = baseline.accuracy
    height, width = scoring.HEIGHT, scoring.WIDTH
    monkeypatch.setattr(scoring, "FRAMES", 1)
    (tmp_path / "test").mkdir()
    (tmp_path / "test/rgb_0001.jpg").touch()
    # One HWC image whose channel c holds c, and a disparity ramp the truth is an affine function of.
    image = np.broadcast_to(np.arange(3, dtype=np.float32), (height, width, 3))
    disparity = np.add.outer(np.arange(height) * 0.002, np.arange(width) * 0.001) + 0.5
    truth = (1 / (0.8 * scoring.resize_align_corners(disparity, 480, 640) + 0.1)).astype(np.float32)
    monkeypatch.setattr(scoring, "load_sample", lambda root, path: (image, truth))

    def run(names: Any, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        tensor = inputs["pixel_values"]
        assert tensor.shape == (1, 3, height, width)
        assert [float(tensor[0, channel].min()) for channel in range(3)] == [0, 1, 2]
        assert [float(tensor[0, channel].max()) for channel in range(3)] == [0, 1, 2]
        return [disparity[None].astype(np.float32)]

    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="pixel_values")], run=run)
    monkeypatch.setattr(baseline.ort, "InferenceSession", lambda *args, **kwargs: session)
    output = tmp_path / "baseline.json"
    baseline.main(["--onnx", "model.onnx", "--dataset", f"nyu-depth-v2-val={tmp_path}", "--output", str(output)])

    result = json.loads(output.read_text())
    assert result["samples"] == 1
    assert result["metrics"]["abs_rel"] < 1e-5
    assert result["metrics"]["delta1"] == 1


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    result = accuracy["datasets"]["nyu-depth-v2-val"]
    assert result["evaluated_samples"] == result["available_samples"] == 654
