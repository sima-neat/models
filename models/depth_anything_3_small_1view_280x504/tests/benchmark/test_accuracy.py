from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

GRID = (280, 504)


def _nyu_test_set(dataset: Path, accuracy: ModuleType) -> None:
    """All 654 official test images across the archive's splits, each with millimeter ground truth of 2 m."""
    cv2 = pytest.importorskip("cv2")
    truth = np.full((480, 640), 2000, np.uint16)
    for index in range(accuracy.FRAMES):
        split = dataset / accuracy.SPLITS[index % 3]
        split.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(split / f"rgb_{index:04}.jpg"), np.full((48, 64, 3), index % 256, np.uint8))
        assert cv2.imwrite(str(split / f"sync_depth_{index:04}.png"), truth)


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


def _depth_and_confidence(tensor: np.ndarray) -> list[np.ndarray]:
    """What the device returns for a prepared image, NCHW: a positive depth that follows every input pixel, and a
    confidence map."""
    depth = (1 + np.abs(tensor).sum(axis=-1)).astype(np.float32)
    return [depth.reshape(1, 1, *GRID), np.ones((1, 1, *GRID), np.float32)]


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
    # Mixed geometry, shrinking and enlarging, and two images past the queue depth.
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


def test_fp32_baseline_feeds_the_onnx_accuracys_published_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline, preprocess = load_script("fp32_baseline_accuracy"), load_script("preprocess")
    accuracy = baseline.accuracy
    dataset = tmp_path / "nyu"
    _nyu_test_set(dataset, accuracy)
    feeds = []

    class Session:
        def __init__(self, path: str, options: Any, providers: list[str]) -> None:
            assert path == "model.onnx"

        def run(self, names: Any, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            feeds.append(inputs["image"])
            return [np.full((1, 1, *GRID), 4.0, np.float32), np.ones((1, 1, *GRID), np.float32)]

    monkeypatch.setattr(baseline.ort, "InferenceSession", Session)
    monkeypatch.setattr(baseline.ort, "SessionOptions", SimpleNamespace)
    output = tmp_path / "fp32.json"

    arguments = ["--onnx", "model.onnx", "--dataset", f"nyu-depth-v2-default={dataset}", "--output", str(output)]
    baseline.main([*arguments, "--limit", "2"])

    images = accuracy.subset.sample(accuracy.frames(dataset), 2)
    expected = [preprocess.preprocess_image(image.read_bytes()).transpose(2, 0, 1)[None] for image in images]
    for feed, published in zip(feeds, expected, strict=True):
        np.testing.assert_array_equal(feed, published, strict=True)
    assert json.loads(output.read_text())["metrics"] == pytest.approx({"abs_rel": 0, "delta1": 1}, abs=1e-9)


def test_accuracy_meets_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    result = accuracy["datasets"]["nyu-depth-v2-default"]
    assert result["evaluated_samples"] == result["available_samples"] == 654
