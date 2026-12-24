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


class _Session:
    """An ONNX Runtime stand-in that maps the model input to an inverse depth."""

    def __init__(self, depth: Callable[[np.ndarray], np.ndarray]) -> None:
        self.depth = depth
        self.feeds: list[np.ndarray] = []

    def run(self, _: list[str], inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        (pixels,) = inputs.values()
        self.feeds.append(pixels)
        return [self.depth(pixels)]

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]


def _brightness(pixels: np.ndarray) -> np.ndarray:
    return 1 + np.abs(pixels.sum(axis=1)).astype(np.float32)


def test_baseline_clamps_the_bicubic_overshoot_to_the_pixel_range(load_script: Callable[[str], ModuleType]) -> None:
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    baseline = load_script("baseline_accuracy")
    # Black and white stripes, enlarged: bicubic resizing overshoots both ends at every edge.
    stripes = np.zeros((96, 128, 3), np.uint8)
    stripes[:, ::16] = stripes[:, 1::16] = 255
    raw = cv2.resize(stripes.astype(np.float32), GRID[::-1], interpolation=cv2.INTER_CUBIC)

    result = baseline.preprocess_image(stripes)

    assert raw.min() < -1 and raw.max() > 256
    assert (result.shape, result.dtype) == ((*GRID, 3), np.float32)
    np.testing.assert_allclose((result * baseline.STD + baseline.MEAN) * 255, np.clip(raw, 0, 255), atol=1e-3)


@pytest.mark.parametrize(
    "depth",
    [
        pytest.param(np.ones((1, 518, 392), np.float32), id="transposed"),
        pytest.param(np.full((1, *GRID), np.nan, np.float32), id="non-finite"),
    ],
)
def test_baseline_rejects_a_transposed_or_non_finite_output(
    tmp_path: Path, load_script: Callable[[str], ModuleType], depth: np.ndarray
) -> None:
    pytest.importorskip("onnxruntime")
    baseline = load_script("baseline_accuracy")
    images = _nyu_images(tmp_path, (480, 640))

    with contextlib.closing(baseline.predict(_Session(lambda _: depth), tmp_path, images)) as predictions:
        with pytest.raises(ValueError, match=r"rgb_00000.jpg: expected a finite \[1, 392, 518\] depth map"):
            next(predictions)


@pytest.mark.parametrize("validate_only", [False, True])
def test_baseline_scores_every_image_and_writes_nothing_when_only_validating(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch, validate_only: bool
) -> None:
    pytest.importorskip("onnxruntime")
    baseline = load_script("baseline_accuracy")
    dataset, converted, output = tmp_path / "nyu", tmp_path / "converted", tmp_path / "results"
    images = _nyu_images(dataset, (480, 640), (120, 900), (700, 300))
    converted.mkdir()
    (converted / "model.onnx").write_bytes(b"onnx")
    session, opened = _Session(_brightness), []
    monkeypatch.setattr(baseline.accuracy, "FRAMES", len(images))
    monkeypatch.setattr(baseline.onnx_baseline, "open_session", lambda graph: opened.append(graph) or session)
    arguments = ["--model-dir", str(converted), "--dataset", f"nyu-depth-v2-val={dataset}", "--output", str(output)]

    assert baseline.main([*arguments, *(["--validate-only"] if validate_only else [])]) == 0

    assert opened == [converted / "model.onnx"]
    assert [(feed.shape, feed.dtype) for feed in session.feeds] == [((1, 3, *GRID), np.float32)] * (
        1 if validate_only else 3
    )
    if validate_only:
        assert not output.exists()
        return
    report = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    assert report["evaluated_samples"] == report["available_samples"] == 3
    (reference,) = report["reference_metrics"]
    assert reference["dataset"] == {"id": "nyu-depth-v2", "split": "test"}
    scores = []
    for image, feed in zip(sorted(images), session.feeds, strict=True):
        scores.append(baseline.accuracy.score(_brightness(feed)[0], baseline.accuracy.read_sample(dataset, image)[1]))
    assert (reference["metrics"]["abs_rel"], reference["metrics"]["delta1"]) == pytest.approx(np.mean(scores, axis=0))
    assert (output / "reference-metrics.yaml").is_file()


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    result = accuracy["datasets"]["nyu-depth-v2-val"]
    assert result["evaluated_samples"] == result["available_samples"] == 654
