from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

GRID = (392, 518)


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


def test_resize_align_corners_keeps_the_corners(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    image = np.arange(12, dtype=np.float64).reshape(3, 4)

    resized = accuracy.resize_align_corners(image, 5, 7)

    assert resized.shape == (5, 7)
    assert [resized[0, 0], resized[0, -1], resized[-1, 0], resized[-1, -1]] == [0, 3, 8, 11]
    # The centre samples source row 1.0 and column 1.5: 1 * 4 + 1.5.
    assert resized[2, 3] == pytest.approx(5.5)


def test_inverse_depth_rejects_a_transposed_or_non_finite_map(
    tmp_path: Path, pyneat_runners: Callable, load_script: Callable[[str], ModuleType]
) -> None:
    pyneat_runners(_inverse_depth)
    inference = load_script("inference")
    package = tmp_path / "package"
    package.mkdir()
    (package / "depth_anything_v2_small_392x518_w8a16_mpk.tar.gz").touch()

    with inference.DepthAnythingV2Small392x518(package) as model:
        # A 518x392 map has the same element count as 392x518 but scrambled pixel positions.
        transposed = SimpleNamespace(to_numpy=lambda copy=True: np.ones((1, 518, 392), np.float32))
        non_finite = SimpleNamespace(to_numpy=lambda copy=True: np.full((1, 392, 518), np.nan, np.float32))
        with pytest.raises(RuntimeError, match="expected a finite 392x518 depth map"):
            model.inverse_depth([transposed])
        with pytest.raises(RuntimeError, match="expected a finite 392x518 depth map"):
            model.inverse_depth([non_finite])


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
    (package / "depth_anything_v2_small_392x518_w8a16_mpk.tar.gz").touch()
    # Mixed geometry, and two images past the queue depth.
    images = _nyu_images(tmp_path, (480, 640), (120, 900), (700, 300), (392, 518), (50, 60), (481, 641))

    with inference.DepthAnythingV2Small392x518(package) as model:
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
