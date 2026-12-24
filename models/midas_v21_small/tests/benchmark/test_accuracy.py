from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

GRID = (256, 256)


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

    assert abs_rel == pytest.approx(0.0, abs=1e-5)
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


def test_the_prediction_is_resized_bicubically_to_the_ground_truth(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    # The model's 256x256 map of a left-to-right ramp, resized to NYU's 640x480.
    ramp = np.tile(np.linspace(1.0, 2.0, 256, dtype=np.float32), (256, 1))

    resized = accuracy.resize_bicubic(ramp, 480, 640)

    assert resized.shape == (480, 640)
    assert np.all(np.diff(resized[240]) >= -1e-6)
    np.testing.assert_allclose(resized[:, 320], resized[0, 320], atol=1e-6)
    np.testing.assert_allclose(accuracy.resize_bicubic(np.full((256, 256), 5.0), 480, 640), 5.0, atol=1e-5)


def test_score_rejects_ground_truth_without_depth(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")

    with pytest.raises(ValueError, match="no valid depth"):
        accuracy.score(np.ones((4, 4)), np.zeros((4, 4), np.float32))


def test_the_baseline_takes_only_the_validation_dataset(
    tmp_path: Path, load_script: Callable[[str], ModuleType], capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = load_script("baseline_accuracy")
    arguments = ["--model-dir", str(tmp_path), "--output", str(tmp_path / "baseline")]

    with pytest.raises(SystemExit):
        baseline.main([*arguments, "--dataset", f"nyu-depth-v2-cal={tmp_path}"])
    assert "--dataset must be nyu-depth-v2-val=<directory>" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="has no images under test/"):
        baseline.main([*arguments, "--dataset", f"nyu-depth-v2-val={tmp_path}"])


def test_the_baseline_resizes_before_scaling_and_clamps_like_neat(load_script: Callable[[str], ModuleType]) -> None:
    baseline, calibration = load_script("baseline_accuracy"), load_script("calibration")
    # A sharp edge makes bicubic overshoot past 255 and below 0 before the clamp.
    image = np.zeros((480, 640, 3), np.uint8)
    image[:, 320:] = 255

    pixels = baseline.preprocess_image(image)

    assert pixels.shape == (256, 256, 3) and pixels.dtype == np.float32
    np.testing.assert_allclose(pixels.min(axis=(0, 1)), -calibration.MEAN / calibration.STD, rtol=1e-6)
    np.testing.assert_allclose(pixels.max(axis=(0, 1)), (1 - calibration.MEAN) / calibration.STD, rtol=1e-6)


def _nyu_images(root: Path, *sizes: tuple[int, int]) -> list[Path]:
    """One textured RGB test image per (height, width), each with a 480x640 ground truth between 1 and 5 m."""
    cv2 = pytest.importorskip("cv2")
    (root / "test").mkdir(parents=True, exist_ok=True)
    (root / "annotations/depth_test").mkdir(parents=True, exist_ok=True)
    rows, columns = np.indices((480, 640))
    truth = (1000 + rows * 4 + columns * 3).astype(np.uint16)
    images = []
    for index, (height, width) in enumerate(sizes):
        y, x = np.indices((height, width))
        rgb = np.stack([y * 255 // height, x * 255 // width, (y * 7 + x * 13 + index * 40) % 256], axis=-1)
        image = root / f"test/rgb_{index:05}.jpg"
        assert cv2.imwrite(str(image), rgb.astype(np.uint8)[:, :, ::-1])
        assert cv2.imwrite(str(root / f"annotations/depth_test/sync_depth_{index:05}.png"), truth)
        images.append(image)
    return images


def _inverse_depth(frame: np.ndarray) -> list[np.ndarray]:
    """What the device returns for an RGB image, NCHW: a positive inverse depth that follows the image's pixels."""
    return [(1 + np.resize(frame.sum(axis=-1), (1, 1, *GRID))).astype(np.float32)]


def test_queued_inverse_depth_matches_synchronous_infer(
    tmp_path: Path, pyneat_runners: Callable, load_script: Callable[[str], ModuleType]
) -> None:
    pyneat_runners(_inverse_depth)
    accuracy, inference = load_script("accuracy"), load_script("inference")
    package = tmp_path / "package"
    package.mkdir()
    (package / "midas_v21_small_w8a8_mpk.tar.gz").touch()
    # Mixed geometry, and two images past the queue depth.
    images = _nyu_images(tmp_path, (480, 640), (120, 900), (700, 300), (256, 256), (50, 60), (481, 641))

    with inference.MidasV21Small(package) as model:
        with contextlib.closing(accuracy.predict(model, tmp_path, images)) as predictions:
            queued = list(predictions)
        expected = []
        for image in images:
            rgb, depth = accuracy.read_sample(tmp_path, image)
            expected.append((model.infer(rgb), depth))

    assert len(queued) == len(expected)
    for (inverse_depth, depth), (expected_inverse_depth, expected_depth) in zip(queued, expected):
        np.testing.assert_array_equal(inverse_depth, expected_inverse_depth, strict=True)
        np.testing.assert_array_equal(depth, expected_depth, strict=True)
    assert len({inverse_depth.tobytes() for inverse_depth, _ in queued}) == len(images)
    assert accuracy.mean_scores(images, iter(queued)) == accuracy.mean_scores(images, iter(expected))


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    result = accuracy["datasets"]["nyu-depth-v2-val"]
    assert result["evaluated_samples"] == result["available_samples"] == 654
