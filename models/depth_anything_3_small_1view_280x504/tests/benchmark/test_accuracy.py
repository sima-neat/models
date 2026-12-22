from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

GRID = (280, 504)


def _nyu_images(directory: Path, *sizes: tuple[int, int]) -> list[Path]:
    """One textured RGB image per (height, width) with a 480x640 ground truth between 1 and 5 m."""
    cv2 = pytest.importorskip("cv2")
    rows, columns = np.indices((480, 640))
    truth = (1000 + rows * 4 + columns * 3).astype(np.uint16)
    images = []
    for index, (height, width) in enumerate(sizes):
        y, x = np.indices((height, width))
        rgb = np.stack([y * 255 // height, x * 255 // width, (y * 7 + x * 13 + index * 40) % 256], axis=-1)
        image = directory / f"rgb_{index:04}.jpg"
        assert cv2.imwrite(str(image), rgb.astype(np.uint8)[:, :, ::-1])
        assert cv2.imwrite(str(directory / f"sync_depth_{index:04}.png"), truth)
        images.append(image)
    return images


def _depth_and_confidence(frame: np.ndarray) -> list[np.ndarray]:
    """What the device returns for an image, NCHW: a positive depth that follows its pixels, and a confidence map."""
    depth = 1 + np.resize(np.abs(frame).sum(axis=-1), (1, 1, *GRID))
    return [depth.astype(np.float32), np.ones((1, 1, *GRID), np.float32)]


def test_relative_depth_alignment_recovers_an_inverse_affine_transform(
    load_script: Callable[[str], ModuleType],
) -> None:
    accuracy = load_script("accuracy")
    rows, columns = np.indices((accuracy.HEIGHT, accuracy.WIDTH))
    depth = 1 + rows * 0.001 + columns * 0.0005
    _, (width, height), (left, top) = accuracy.cover_geometry(640, 480)
    ys, xs = np.indices((480, 640))
    u = np.clip(np.floor((xs + 0.5) * width / 640 - left).astype(int), 0, accuracy.WIDTH - 1)
    v = np.clip(np.floor((ys + 0.5) * height / 480 - top).astype(int), 0, accuracy.HEIGHT - 1)
    truth = 1 / (0.8 / depth[v, u] + 0.1)
    assert accuracy.score(depth, truth) == pytest.approx({"abs_rel": 0, "delta1": 1}, abs=1e-10)
    # Ground truth outside the Eigen crop is not scored.
    truth[:45] = 9
    truth[471:] = 9
    truth[:, :41] = 9
    truth[:, 601:] = 9
    assert accuracy.score(depth, truth) == pytest.approx({"abs_rel": 0, "delta1": 1}, abs=1e-10)


def test_test_split_excludes_train_and_rejects_duplicates(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    accuracy = load_script("accuracy")
    for split in (*accuracy.SPLITS, "train"):
        (tmp_path / split).mkdir()
    for index in range(654):
        (tmp_path / accuracy.SPLITS[index % 3] / f"rgb_{index:04}.jpg").touch()
    (tmp_path / "train/rgb_9999.jpg").touch()
    images = accuracy.frames(tmp_path)
    assert len(images) == 654 and all(image.parent.name != "train" for image in images)
    (tmp_path / "cal/rgb_0000.jpg").touch()
    with pytest.raises(ValueError, match="distinct"):
        accuracy.frames(tmp_path)


def test_queued_depth_matches_synchronous_infer(
    tmp_path: Path, pyneat_runners: Callable, load_script: Callable[[str], ModuleType]
) -> None:
    pyneat_runners(_depth_and_confidence)
    accuracy, inference = load_script("accuracy"), load_script("inference")
    package = tmp_path / "package"
    package.mkdir()
    (package / "depth_anything_3_small_1view_280x504_w8a16_mpk.tar.gz").touch()
    # Mixed geometry, and two images past the queue depth.
    images = _nyu_images(tmp_path, (480, 640), (120, 900), (700, 300), (280, 504), (50, 60), (481, 641))

    with inference.DepthAnything3Small1view280x504(package) as model:
        with contextlib.closing(accuracy.predict(model, images)) as predictions:
            queued = list(predictions)
        expected = []
        for image in images:
            rgb, truth = accuracy.read_sample(image)
            expected.append((model.infer(rgb).depth, truth))

    assert len(queued) == len(expected)
    for (depth, truth), (expected_depth, expected_truth) in zip(queued, expected):
        np.testing.assert_array_equal(depth, expected_depth, strict=True)
        np.testing.assert_array_equal(truth, expected_truth, strict=True)
    assert len({depth.tobytes() for depth, _ in queued}) == len(images)
    assert accuracy.mean_scores(iter(queued), len(images)) == accuracy.mean_scores(iter(expected), len(images))


def test_baseline_feeds_the_onnx_a_normalized_center_crop(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("onnxruntime")
    baseline = load_script("baseline_accuracy")
    # Red follows the source row and green the column, from 0 to 254.
    images = _nyu_images(tmp_path, (480, 640), (700, 300), (50, 60))
    feeds = []

    def run(names: list[str], inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert names == list(baseline.OUTPUTS)
        (pixels,) = inputs.values()
        feeds.append(pixels)
        return _depth_and_confidence(pixels[0].transpose(1, 2, 0))

    with contextlib.closing(baseline.predict(SimpleNamespace(run=run), images)) as predictions:
        truths = [truth for _, truth in predictions]

    for feed, (height, width) in zip(feeds, ((480, 640), (700, 300), (50, 60)), strict=True):
        assert (feed.shape, feed.dtype) == ((1, 3, *GRID), np.float32)
        rgb = (feed[0].transpose(1, 2, 0) * baseline.STD + baseline.MEAN) * 255
        # The crop spans the full width and the middle rows, with the image's aspect ratio kept.
        kept = GRID[0] * width / (GRID[1] * height)
        assert rgb[0, :, 0].mean() == pytest.approx(127 * (1 - kept), abs=6)
        assert rgb[-1, :, 0].mean() == pytest.approx(127 * (1 + kept), abs=6)
        assert (rgb[:, 0, 1].mean(), rgb[:, -1, 1].mean()) == pytest.approx((0, 254), abs=6)
    # Each prediction pairs with its own image's ground truth, in selection order.
    for truth, image in zip(truths, images, strict=True):
        np.testing.assert_array_equal(truth, baseline.accuracy.read_ground_truth(image), strict=True)


def test_accuracy_meets_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    result = accuracy["datasets"]["nyu-depth-v2-default"]
    assert result["evaluated_samples"] == result["available_samples"] == 654
