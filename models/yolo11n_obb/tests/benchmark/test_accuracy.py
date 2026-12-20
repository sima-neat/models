from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

# The polygon-overlap tests need the real shapely, which only the DevKit's accuracy environment installs.
NEEDS_SHAPELY = pytest.mark.skipif(importlib.util.find_spec("shapely") is None, reason="needs shapely")
DOTA_VAL = "dota-v1-0-val"
# The images in DOTA-v1.0 val.
DOTA_VAL_IMAGES = 458


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_dota_val_image_and_class_within_the_detection_cap(accuracy: dict[str, Any]) -> None:
    dota = accuracy["datasets"][DOTA_VAL]
    details = dota["details"]

    # A sampled run, or a dataset missing images, reports fewer than the whole split.
    assert dota["evaluated_samples"] == dota["available_samples"] == DOTA_VAL_IMAGES
    # DOTA-v1.0 val labels all 15 classes.
    assert len(details["class_ap50"]) == 15
    # Every image has at least one window, and each window keeps at most 300 detections before the merge.
    assert details["tiles"] >= dota["evaluated_samples"]
    assert 0 < details["detections"] <= 300 * details["tiles"]


@pytest.fixture
def inference(pyneat_runners: Callable, load_script: Callable[[str], ModuleType]) -> ModuleType:
    pytest.importorskip("cv2")
    return load_script("inference")


@pytest.fixture
def model_package_dir(tmp_path: Path) -> Path:
    """An extracted single-build package as the download ZIP lays it out."""
    package = tmp_path / "yolo11n_obb_w8a8"
    package.mkdir()
    (package / "yolo11n_obb_w8a8_mpk.tar.gz").touch()
    (package / "licenses").mkdir()
    return package


def _detections(inference: ModuleType, rows: list[list[float]]) -> object:
    """OrientedDetections from rows [x, y, w, h, angle, score, class]."""
    table = np.array(rows, dtype=np.float64).reshape(-1, 7)
    boxes = table[:, :5]
    return inference.OrientedDetections(
        boxes=boxes,
        corners=inference.Yolo11nObb.corners(boxes),
        scores=table[:, 5],
        class_ids=table[:, 6].astype(np.int64),
    )


def _decode(inference: ModuleType, outputs: list[np.ndarray]) -> np.ndarray:
    """Decode one full 1024x1024 window at the image origin, where image pixels are input pixels."""
    return inference.Yolo11nObb.decode_window(outputs, (0, 0, 1024, 1024), 1024, 1024)


def _board_outputs(inference: ModuleType) -> list[np.ndarray]:
    """Head outputs in which no class scores above the threshold."""
    outputs = [np.zeros(shape, np.float32) for shape in inference.OUTPUT_SHAPES]
    for logits in outputs[3:6]:
        logits[:] = -20.0
    return outputs


def _distance_logits(distances: list[int]) -> np.ndarray:
    """DFL logits that split each side's weight equally between the bins either side of its distance, so the
    expected distance lands on it and the most likely bin does not."""
    logits = np.full((4, 16), -50.0, np.float32)
    for side, distance in enumerate(distances):
        logits[side, [distance - 1, distance + 1]] = 50.0
    return logits.ravel()


def _angle_logit(angle: float) -> float:
    """The raw logit Ultralytics decodes to angle: the inverse of (sigmoid(logit) - 0.25) * pi."""
    probability = angle / math.pi + 0.25
    return math.log(probability / (1 - probability))


def _one_box(inference: ModuleType, angle: float = 0.3, column: int = 20, logit: float = 3.0) -> list[np.ndarray]:
    """Head outputs with one class-2 box at the stride-16 anchor in row 15 and the given column."""
    outputs = _board_outputs(inference)
    outputs[1][0, 15, column] = _distance_logits([1, 2, 3, 4])
    outputs[4][0, 15, column, 2] = logit
    outputs[7][0, 15, column, 0] = _angle_logit(angle)
    return outputs


def test_decode_places_the_box_at_its_expected_side_distances(inference: ModuleType) -> None:
    outputs = _one_box(inference, angle=-0.7)

    ((x, y, w, h, theta, score, label),) = _decode(inference, outputs)

    assert (theta, label) == (pytest.approx(-0.7, abs=1e-6), 2)
    np.testing.assert_allclose(score, 1 / (1 + np.exp(-3.0)), rtol=1e-6)
    np.testing.assert_allclose([w, h], [4 * 16, 6 * 16], rtol=1e-6)
    # Stride 16, row 15, column 20: the anchor centre is (20.5, 15.5) cells. In the box's own frame it lies 1, 2, 3
    # and 4 cells from the left, top, right and bottom sides.
    cos, sin = math.cos(theta), math.sin(theta)
    dx, dy = 20.5 * 16 - x, 15.5 * 16 - y
    along, across = dx * cos + dy * sin, -dx * sin + dy * cos
    np.testing.assert_allclose(
        [w / 2 + along, h / 2 + across, w / 2 - along, h / 2 - across], [16, 32, 48, 64], atol=1e-4
    )


def test_decode_keeps_at_most_the_best_300_detections(inference: ModuleType) -> None:
    # Boxes two cells wide on every stride-8 anchor of the first five rows; neighbours overlap below NMS_IOU.
    outputs = _board_outputs(inference)
    outputs[0][0, :5] = _distance_logits([1, 1, 1, 1])
    outputs[3][0, :5, :, :2] = np.linspace(0, 4, 5 * 128 * 2).reshape(5, 128, 2)

    detections = _decode(inference, outputs)

    assert len(detections) == 300
    assert (np.diff(detections[:, 5]) <= 0).all()
    np.testing.assert_allclose(detections[0, 5], 1 / (1 + np.exp(-4.0)), rtol=1e-6)


def test_decode_suppresses_overlaps_within_a_class_only(inference: ModuleType) -> None:
    # Two neighbouring stride-8 anchors with the default 15-cell boxes overlap far above NMS_IOU.
    outputs = _board_outputs(inference)
    outputs[3][0, 10, 10, [2, 5]] = [3.0, 1.0]
    outputs[3][0, 10, 11, [2, 5]] = [2.0, 2.0]

    detections = _decode(inference, outputs)

    np.testing.assert_array_equal(detections[:, 6], [2, 5])
    np.testing.assert_allclose(detections[:, 0], [10.5 * 8, 11.5 * 8])


def test_decode_returns_nothing_when_no_score_clears_the_threshold(inference: ModuleType) -> None:
    outputs = _board_outputs(inference)
    # sigmoid(-4.597) is above LOGIT_FLOOR's score but just below the OBB validator's 0.01 cutoff.
    outputs[5][0, :2, :2, 3] = -4.597

    assert _decode(inference, outputs).shape == (0, 7)


@pytest.mark.parametrize(("output", "value"), [(0, np.nan), (4, np.inf), (7, np.nan)], ids=["box", "class", "angle"])
def test_decode_rejects_non_finite_outputs(output: int, value: float, inference: ModuleType) -> None:
    outputs = _board_outputs(inference)
    outputs[output][0, 1, 2, 0] = value

    with pytest.raises(ValueError, match="non-finite"):
        _decode(inference, outputs)


def test_decode_window_undoes_the_letterbox_and_adds_the_window_offset(inference: ModuleType) -> None:
    outputs = _one_box(inference)
    ((x, y, w, h, angle, score, label),) = _decode(inference, outputs)

    # An 800x600 image is one window, scaled by 1.28 and padded by 128 rows above.
    (scaled,) = inference.Yolo11nObb.decode_window(outputs, (0, 0, 1024, 1024), 800, 600)
    # An 824-pixel-wide image's window ends past its edge, so its 824x1024 crop is padded by 100 columns.
    (padded,) = inference.Yolo11nObb.decode_window(outputs, (0, 1113, 1024, 2137), 824, 3000)

    np.testing.assert_allclose(scaled, [x / 1.28, (y - 128) / 1.28, w / 1.28, h / 1.28, angle, score, label])
    np.testing.assert_allclose(padded, [x - 100, y + 1113, w, h, angle, score, label])


def test_tile_windows_follow_the_dota_split(inference: ModuleType) -> None:
    windows = inference.Yolo11nObb.tile_windows

    assert windows(800, 600) == [(0, 0, 1024, 1024)]
    assert windows(1280, 720) == [(0, 0, 1024, 1024), (256, 0, 1280, 1024)]
    # Windows step 824 pixels; the last moves back to end at the image edge.
    assert [x for x, _, _, _ in windows(2700, 900)] == [0, 824, 1648, 1676]


@pytest.mark.parametrize(("width", "height"), [(800, 600), (2700, 900)], ids=["upscaled", "last-window"])
def test_window_tensors_match_the_calibration_tiles(
    width: int, height: int, inference: ModuleType, load_script: Callable[[str], ModuleType]
) -> None:
    calibration = load_script("calibration")
    image = np.random.default_rng(width).integers(0, 256, (height, width, 3), np.uint8)

    windows = inference.Yolo11nObb.tile_windows(width, height)

    assert windows == calibration.tile_windows(width, height)
    x0, y0, x1, y1 = windows[-1]
    crop = image[y0:y1, x0:x1]
    np.testing.assert_array_equal(inference.Yolo11nObb.window_tensor(crop).array, calibration.preprocess_tile(crop))


def test_infer_merges_the_windows_into_owned_image_detections(
    inference: ModuleType, pyneat_runners: Callable, model_package_dir: Path
) -> None:
    """A 1280x720 image has two windows, 256 pixels apart. Each sees the same object at the same image position,
    16 stride-16 columns apart in its own input. The merge keeps the first window's higher-scoring copy."""
    image = np.zeros((720, 1280, 3), np.uint8)
    first_window = _one_box(inference)
    second_window = _one_box(inference, column=4, logit=2.5)
    windows = iter([first_window, second_window])
    pyneat_runners(lambda window_input: next(windows))
    kept = inference.Yolo11nObb.decode_window(first_window, (0, 0, 1024, 1024), 1280, 720)
    dropped = inference.Yolo11nObb.decode_window(second_window, (256, 0, 1280, 1024), 1280, 720)

    with inference.Yolo11nObb(model_package_dir) as model:
        found = model.infer(image)

    np.testing.assert_allclose(dropped[:, :5], kept[:, :5], atol=1e-4)
    assert dropped[0, 5] < kept[0, 5]
    np.testing.assert_array_equal(found.boxes, kept[:, :5])
    np.testing.assert_array_equal(found.scores, kept[:, 5])
    np.testing.assert_array_equal(found.corners, inference.Yolo11nObb.corners(kept[:, :5]))
    assert found.class_ids.tolist() == [2] and found.class_ids.dtype == np.int64


def test_cli_prints_confident_detections_with_their_class_name_and_corners(
    inference: ModuleType,
    pyneat_runners: Callable,
    model_package_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    image = tmp_path / "aerial.png"
    assert cv2.imwrite(str(image), np.zeros((1024, 1024, 3), np.uint8))
    outputs = _one_box(inference, angle=0.0)
    # A second box at score sigmoid(-2), about 0.12, is returned but not printed.
    outputs[3][0, 0, 0, 5] = -2.0
    pyneat_runners(lambda window_input: outputs)

    assert inference.main(["--model-package-dir", str(model_package_dir), "--input", str(image)]) == 0

    (line,) = capsys.readouterr().out.splitlines()
    # float32 rounding decides whether the zero angle prints as -0.000 or 0.000, so its sign is not checked.
    assert line.replace("-0.000]", "0.000]") == (
        "class=storage-tank score=0.953 box=[344.0, 264.0, 64.0, 96.0, 0.000] "
        "corners=376.0,312.0 376.0,216.0 312.0,216.0 312.0,312.0"
    )


def _outputs_for(inference: ModuleType, window_input: np.ndarray) -> list[np.ndarray]:
    """What the stand-in device returns for one window: nothing for a black centre, else one box whose score and
    angle follow the letterboxed window's centre pixel."""
    value = float(window_input[512, 512, 0])
    if value == 0:
        return _board_outputs(inference)
    return _one_box(inference, angle=value, logit=value * 16 - 2)


def test_predict_matches_synchronous_infer_across_window_layouts(
    inference: ModuleType,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    model_package_dir: Path,
    tmp_path: Path,
) -> None:
    cv2 = pytest.importorskip("cv2")
    accuracy = load_script("accuracy")
    pyneat_runners(lambda window_input: _outputs_for(inference, window_input))
    # One window, two side by side with different centres, two stacked with a black centre, and a small image.
    layouts = {"P0001.png": (600, 800), "P0002.png": (720, 1280), "P0003.png": (1100, 900), "P0004.png": (40, 60)}
    images = {name: np.full((*shape, 3), 200, np.uint8) for name, shape in layouts.items()}
    images["P0002.png"][:, 640:] = 30
    images["P0003.png"][:] = 0
    for name, image in images.items():
        assert cv2.imwrite(str(tmp_path / name), image[:, :, ::-1])

    with inference.Yolo11nObb(model_package_dir) as model:
        detections, tiles, _ = accuracy.predict(model, tmp_path, list(images))
        expected = {name: model.infer(image) for name, image in images.items()}

    assert tiles == 1 + 2 + 2 + 1
    assert list(detections) == list(images)
    for name, found in detections.items():
        for field in ("boxes", "corners", "scores", "class_ids"):
            np.testing.assert_array_equal(getattr(found, field), getattr(expected[name], field))
    # P0002's windows place their boxes 256 pixels apart, so the merge keeps both.
    assert [len(found.scores) for found in detections.values()] == [1, 2, 0, 1]
    # The 64-pixel input box shrinks by each image's letterbox gain: 1.28 for 800x600 and 1024 / 60 for 60x40.
    widths = [detections[name].boxes[0, 2] for name in ("P0001.png", "P0004.png")]
    np.testing.assert_allclose(widths, [64 / 1.28, 64 * 60 / 1024])


def test_baseline_runs_the_windows_infer_runs_and_merges_them_the_same_way(
    inference: ModuleType,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    model_package_dir: Path,
    tmp_path: Path,
) -> None:
    cv2 = pytest.importorskip("cv2")
    baseline = load_script("baseline_accuracy")
    pyneat_runners(lambda window_input: _outputs_for(inference, window_input))
    layouts = {"P0001.png": (600, 800), "P0002.png": (720, 1280), "P0004.png": (40, 60)}
    images = {name: np.full((*shape, 3), 200, np.uint8) for name, shape in layouts.items()}
    images["P0002.png"][:, 640:] = 30
    for name, image in images.items():
        assert cv2.imwrite(str(tmp_path / name), image[:, :, ::-1])

    feeds = []

    def run(names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Return the stand-in device's NHWC heads as the converted graph's NCHW outputs."""
        assert names == baseline.surgery.OUTPUTS
        (batch,) = feed.values()
        feeds.append(batch.shape)
        heads = _outputs_for(inference, batch[0].transpose(1, 2, 0))
        return [head.transpose(0, 3, 1, 2) for head in heads]

    detections = baseline.BASELINE.predict(SimpleNamespace(run=run), tmp_path, list(images))
    with inference.Yolo11nObb(model_package_dir) as model:
        expected = {name: model.infer(image) for name, image in images.items()}

    assert feeds == [(1, 3, 1024, 1024)] * 4
    assert list(detections) == list(images)
    for name, found in detections.items():
        for field in ("boxes", "corners", "scores", "class_ids"):
            np.testing.assert_array_equal(getattr(found, field), getattr(expected[name], field))
    assert [len(found.scores) for found in detections.values()] == [1, 2, 1]


def test_probiou_matches_the_bhattacharyya_closed_form(inference: ModuleType) -> None:
    box = np.array([[50.0, 40.0, 12.0, 6.0, 0.0]])
    # Equal covariances leave only the mean term: D = dx^2 / (8 * w^2 / 12) = 1/6 for dx = 4.
    shifted = box + [4.0, 0, 0, 0, 0]

    np.testing.assert_allclose(inference._probiou(box, shifted), [[1 - math.sqrt(1 - math.exp(-1 / 6))]], atol=1e-6)
    assert inference._probiou(box, box)[0, 0] > 0.999
    assert inference._probiou(box, box + [500.0, 0, 0, 0, 0])[0, 0] < 1e-3


def test_probiou_is_symmetric_and_turns_with_the_boxes(inference: ModuleType) -> None:
    rng = np.random.default_rng(1)
    first = np.column_stack([rng.uniform(0, 50, (6, 2)), rng.uniform(2, 20, (6, 2)), rng.uniform(-1.5, 1.5, 6)])
    second = np.column_stack([rng.uniform(0, 50, (4, 2)), rng.uniform(2, 20, (4, 2)), rng.uniform(-1.5, 1.5, 4)])

    def turned(boxes: np.ndarray, angle: float) -> np.ndarray:
        cos, sin = math.cos(angle), math.sin(angle)
        x, y = boxes[:, 0], boxes[:, 1]
        return np.column_stack([x * cos - y * sin, x * sin + y * cos, boxes[:, 2:4], boxes[:, 4] + angle])

    overlaps = inference._probiou(first, second)
    np.testing.assert_allclose(overlaps, inference._probiou(second, first).T, atol=1e-9)
    np.testing.assert_allclose(overlaps, inference._probiou(turned(first, 0.7), turned(second, 0.7)), atol=1e-6)


@pytest.mark.parametrize("block", [256, 2], ids=["one-block", "across-blocks"])
def test_fast_nms_lets_a_dropped_box_still_drop_others(
    block: int, monkeypatch: pytest.MonkeyPatch, inference: ModuleType
) -> None:
    # Box 2 overlaps box 1, which overlaps box 0, but box 0 does not reach box 2. Greedy NMS would keep 1, 0 and 3.
    # In blocks of two, box 0 is dropped by box 2 from the block before it.
    boxes = np.array([[8.0, 0, 10, 10, 0], [0, 0, 10, 10, 0], [4, 0, 10, 10, 0], [40, 0, 10, 10, 0]])
    merge_iou = inference.Yolo11nObb.MERGE_IOU
    overlaps = inference._probiou(boxes, boxes)
    assert overlaps[1, 0] < merge_iou <= min(overlaps[1, 2], overlaps[2, 0])
    monkeypatch.setattr(inference.Yolo11nObb, "MERGE_BLOCK", block)

    assert inference.Yolo11nObb._fast_nms(boxes, np.array([0.7, 0.9, 0.8, 0.1]), merge_iou).tolist() == [1, 3]


def test_merge_suppresses_overlaps_within_a_class_only(inference: ModuleType) -> None:
    detections = np.array(
        [
            [1.0, 0, 10, 10, 0, 0.7, 4],
            [0.0, 0, 10, 10, 0, 0.9, 1],
            [1.0, 0, 10, 10, 0, 0.8, 1],
        ]
    )

    np.testing.assert_array_equal(inference.Yolo11nObb.merge(detections), detections[[1, 0]])
    assert inference.Yolo11nObb.merge(detections[:0]).shape == (0, 7)


def test_corners_follow_ultralytics_point_order(inference: ModuleType) -> None:
    boxes = np.array([[10.0, 20.0, 4.0, 2.0, 0.0], [0.0, 0.0, 4.0, 2.0, math.pi / 2]])

    np.testing.assert_allclose(
        inference.Yolo11nObb.corners(boxes),
        [[[12, 21], [12, 19], [8, 19], [8, 21]], [[-1, 2], [1, 2], [1, -2], [-1, -2]]],
        atol=1e-12,
    )


def test_ground_truth_reads_classes_and_difficult_flags(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    content = b"imagesource:GoogleEarth\ngsd:0.1\n0 0 4 0 4 2 0 2 ship 1\n1 1 3 1 3 3 1 3 swimming-pool 0\n"

    polygons, labels, difficult = accuracy.ground_truth(content)

    np.testing.assert_array_equal(polygons[0], [[0, 0], [4, 0], [4, 2], [0, 2]])
    assert labels.tolist() == [1, 14] and difficult.tolist() == [True, False]


@NEEDS_SHAPELY
def test_best_overlaps_pick_the_first_of_equal_truths(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    square = np.array([[0.0, 0], [2, 0], [2, 2], [0, 2]])
    truths = np.stack([square + [1, 0], square - [1, 0], square + [10, 0]])
    detections = np.stack([square, square + [10, 0], square + [50, 0]])

    best, index = accuracy.best_overlaps(detections, truths)

    np.testing.assert_allclose(best, [1 / 3, 1, 0])
    assert index.tolist() == [0, 2, -1]


def test_class_ap_counts_dota_task1_matches(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    # In score order: a hit on truth 0, a duplicate of it, a difficult truth 2, no overlap, then truth 1.
    best = np.array([0.8, 0.7, 0.9, 0.0, 0.6])
    truth = np.array([0, 0, 2, -1, 1])
    difficult = np.array([False, False, True])

    def ap(threshold: float) -> float:
        return accuracy.class_ap(best, truth, difficult, 2, threshold)

    # Recall reaches 0.5 at precision 1 and 1.0 at precision 0.5; the difficult match counts neither way.
    assert ap(0.5) == pytest.approx((6 * 1 + 5 * 0.5) / 11)
    assert ap(0.65) == pytest.approx(6 / 11)
    assert ap(0.85) == 0
    # An overlap must exceed the threshold.
    assert ap(0.6) == pytest.approx(6 / 11)


@NEEDS_SHAPELY
def test_score_averages_ap_over_labelled_classes_and_thresholds(
    tmp_path: Path, load_script: Callable[[str], ModuleType], inference: ModuleType
) -> None:
    accuracy = load_script("accuracy")
    (tmp_path / "P0001.txt").write_text("gsd:0.1\n100 100 130 100 130 110 100 110 plane 0\n")
    (tmp_path / "P0002.txt").write_text("200 200 230 200 230 210 200 210 ship 0\n")
    detections = {
        # The plane is found exactly; the ship box is shifted 6 pixels, IoU 240 / 360.
        "P0001.jpg": _detections(inference, [[115.0, 105, 30, 10, 0, 0.9, 0]]),
        "P0002.jpg": _detections(inference, [[221.0, 205, 30, 10, 0, 0.8, 1], [221.0, 205, 30, 10, 0, 0.7, 2]]),
    }

    metrics, class_ap50 = accuracy.score(detections, tmp_path)

    # The ship clears 0.50 to 0.65, four of the ten thresholds; the unlabelled third class is not averaged.
    assert class_ap50 == {"plane": 1.0, "ship": 1.0}
    assert metrics == {"dota_obb_map50": 1.0, "dota_obb_map": pytest.approx((1 + 0.4) / 2)}


def test_score_finds_each_truth_across_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType], inference: ModuleType
) -> None:
    accuracy = load_script("accuracy")

    def axis_aligned_overlaps(detections: np.ndarray, truths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Every box here has angle 0, so axis-aligned IoU equals polygon IoU and CI needs no shapely.
        if not len(detections) or not len(truths):
            return np.zeros(len(detections)), np.full(len(detections), -1)
        found_low, found_high = detections.min(1)[:, None], detections.max(1)[:, None]
        truth_low, truth_high = truths.min(1), truths.max(1)
        overlap = (np.minimum(found_high, truth_high) - np.maximum(found_low, truth_low)).clip(0).prod(2)
        iou = overlap / ((found_high - found_low).prod(2) + (truth_high - truth_low).prod(1) - overlap)
        best = iou.max(1)
        return best, np.where(best > 0, iou.argmax(1), -1)

    monkeypatch.setattr(accuracy, "best_overlaps", axis_aligned_overlaps)
    (tmp_path / "P0001.txt").write_text("100 100 130 100 130 110 100 110 plane 0\n")
    (tmp_path / "P0002.txt").write_text(
        "200 200 230 200 230 210 200 210 plane 1\n0 0 30 0 30 10 0 10 ship 0\n300 300 330 300 330 310 300 310 plane 0\n"
    )
    detections = {
        # A ship where P0001 labels none ranks first, so it is the ship's only miss.
        "P0001.jpg": _detections(inference, [[115.0, 105, 30, 10, 0, 0.9, 0], [500.0, 500, 30, 10, 0, 0.95, 1]]),
        # P0002's truths follow P0001's, its difficult plane first: a truth taken from the wrong image or line
        # turns the ignored match into a duplicate and the found ship into a difficult one.
        "P0002.jpg": _detections(
            inference,
            [[215.0, 205, 30, 10, 0, 0.8, 0], [315.0, 305, 30, 10, 0, 0.7, 0], [15.0, 5, 30, 10, 0, 0.6, 1]],
        ),
    }

    metrics, class_ap50 = accuracy.score(detections, tmp_path)

    assert class_ap50 == {"plane": 1.0, "ship": 0.5}
    assert metrics == {"dota_obb_map50": 0.75, "dota_obb_map": 0.75}
