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
    """inference.py, whose decode_obb reads the one array of rows [x, y, w, h, angle, score, class] that a test's
    device returns, with the array types of Core's oriented-box result."""
    pytest.importorskip("cv2")
    script = load_script("inference")

    def decode_obb(outputs: list[Any]) -> list[SimpleNamespace]:
        (rows,) = (output.to_numpy(copy=False) for output in outputs)
        fields = {
            "geometry": rows[:, :5].astype(np.float32),
            "scores": rows[:, 5].astype(np.float32),
            "class_ids": rows[:, 6].astype(np.int32),
        }
        return [SimpleNamespace(**{name: _HostArray(values) for name, values in fields.items()})]

    script.pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "INT8"
    script.pyneat.decode_obb.side_effect = decode_obb
    return script


class _HostArray:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def to_numpy(self, *, copy: bool) -> np.ndarray:
        return self.values.copy() if copy else self.values


@pytest.fixture
def baseline(inference: ModuleType, load_script: Callable[[str], ModuleType]) -> ModuleType:
    """baseline_accuracy.py, whose ONNX Runtime import the DevKit's test environment lacks."""
    pytest.importorskip("onnxruntime")
    return load_script("baseline_accuracy")


@pytest.fixture
def helpers(inference: ModuleType, load_script: Callable[[str], ModuleType]) -> ModuleType:
    """utils/accuracy_helpers.py, whose window merge accuracy.py and baseline_accuracy.py share."""
    return load_script("utils.accuracy_helpers")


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


def _heads(baseline: ModuleType) -> list[np.ndarray]:
    """The converted graph's NCHW head outputs, with no class scoring above the threshold."""
    heads = {name: np.zeros(shape, np.float32) for name, shape in baseline.surgery.OUTPUT_SHAPES.items()}
    for level in range(3):
        heads[f"class_logit_{level}"][:] = -20.0
    return list(heads.values())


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


def test_host_decoder_places_the_box_at_its_expected_side_distances(baseline: ModuleType) -> None:
    heads = _heads(baseline)
    # The stride-16 cell in row 15, column 20.
    heads[1][0, :, 15, 20] = _distance_logits([1, 2, 3, 4])
    heads[4][0, 2, 15, 20] = 3.0
    heads[7][0, 0, 15, 20] = _angle_logit(-0.7)

    ((x, y, w, h, theta, score, label),) = baseline.decode(heads)

    assert (theta, label) == (pytest.approx(-0.7, abs=1e-6), 2)
    np.testing.assert_allclose(score, 1 / (1 + np.exp(-3.0)), rtol=1e-6)
    np.testing.assert_allclose([w, h], [4 * 16, 6 * 16], rtol=1e-6)
    # In the box's own frame, the cell center lies 1, 2, 3 and 4 cells from the left, top, right and bottom sides.
    cos, sin = math.cos(theta), math.sin(theta)
    dx, dy = 20.5 * 16 - x, 15.5 * 16 - y
    along, across = dx * cos + dy * sin, -dx * sin + dy * cos
    np.testing.assert_allclose(
        [w / 2 + along, h / 2 + across, w / 2 - along, h / 2 - across], [16, 32, 48, 64], atol=1e-4
    )


def test_host_decoder_keeps_only_the_best_class_of_each_cell(baseline: ModuleType) -> None:
    heads = _heads(baseline)
    # Two neighboring stride-8 cells whose default 15-cell boxes overlap far above the NMS threshold. Class 5 of
    # the first cell would survive if every class above the threshold counted, as in Ultralytics' validation.
    heads[3][0, [2, 5], 10, 10] = [3.0, 1.0]
    heads[3][0, 2, 10, 11] = 2.0
    heads[3][0, 5, 10, 12] = 0.5
    # Just below the 0.01 threshold.
    heads[5][0, 3, 0, 0] = -4.597

    rows = baseline.decode(heads)

    # The second cell's box falls to the first one's of its class. The third cell's class differs.
    np.testing.assert_array_equal(rows[:, 6], [2, 5])
    np.testing.assert_allclose(rows[:, 0], [10.5 * 8, 12.5 * 8])


def _bright_object(tile: np.ndarray) -> np.ndarray:
    """The row [x, y, w, h, angle, score, class] of the bright rectangle in a tile, scoring higher the more of the
    tile's width lies left of it, or no row."""
    ys, xs = np.nonzero(tile[:, :, 0] > 180)
    if not len(xs):
        return np.zeros((0, 7))
    left, top, right, bottom = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    score = 0.5 + 0.4 * left / tile.shape[1]
    return np.array([[(left + right) / 2, (top + bottom) / 2, right - left, bottom - top, 0.25, score, 2]])


# Each image's size and the x, y, width, height of its object. Together they overfill the queue and leave a tail.
LAYOUTS = {
    # Two windows, 256 pixels apart. Both see the object.
    "P0001.png": ((720, 1280), (600, 304, 64, 32)),
    # One window, scaled up. Its two scales would differ after rounding: 700 * 1024 / 900 is not a whole number.
    "P0002.png": ((700, 900), (396, 200, 72, 36)),
    # One window beside the image edge, and an odd number of padding pixels.
    "P0003.png": ((1024, 823), (100, 512, 64, 32)),
    "P0004.png": ((40, 61), (20, 8, 16, 8)),
    # Two windows, stacked. Only the second sees the object.
    "P0005.png": ((1100, 900), (300, 1040, 64, 32)),
    # Two windows without an object.
    "P0006.png": ((720, 1280), None),
}


@pytest.fixture
def aerial_images(tmp_path: Path) -> dict[str, np.ndarray]:
    cv2 = pytest.importorskip("cv2")
    images = {}
    for name, ((height, width), box) in LAYOUTS.items():
        images[name] = np.zeros((height, width, 3), np.uint8)
        if box is not None:
            x, y, w, h = box
            images[name][y : y + h, x : x + w] = 255
        assert cv2.imwrite(str(tmp_path / name), images[name])
    return images


def test_predictions_are_merged_boxes_in_image_pixels(
    inference: ModuleType,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    model_package_dir: Path,
    tmp_path: Path,
    aerial_images: dict[str, np.ndarray],
) -> None:
    runners = pyneat_runners(lambda tile: [_bright_object(tile)])

    accuracy = load_script("accuracy")

    with inference.Yolo11nObb(model_package_dir, max_frame_width=1024, max_frame_height=1024) as model:
        found, tiles, _ = accuracy.predict(model, tmp_path, list(aerial_images))

    queued = [tile for (tile,) in runners[0].inputs]
    assert tiles == len(queued) == 2 + 1 + 1 + 1 + 2 + 2
    assert list(found) == list(LAYOUTS)
    empty = found.pop("P0006.png")
    for name in found:
        x, y, w, h = LAYOUTS[name][1]
        np.testing.assert_allclose(found[name].boxes, [[x + w / 2, y + h / 2, w, h, 0.25]])
        np.testing.assert_array_equal(found[name].corners, inference.Yolo11nObb.corners(found[name].boxes))
        assert found[name].class_ids.tolist() == [2] and found[name].class_ids.dtype == np.int64
    # The merge keeps the first window's copy, whose object lies farther right in its tile.
    np.testing.assert_allclose(found["P0001.png"].scores, [0.5 + 0.4 * 600 / 1024], rtol=1e-6)

    assert (empty.boxes.shape, empty.corners.shape, empty.scores.shape) == ((0, 5), (0, 4, 2), (0,))

    # Neat 0.6.2 decodes oriented boxes only when its letterbox scales both sides alike.
    for tile in queued:
        height, width = tile.shape[:2]
        assert max(height, width) == 1024 or height == width


def test_baseline_maps_a_letterboxed_box_to_image_pixels(
    baseline: ModuleType, tmp_path: Path, aerial_images: dict[str, np.ndarray]
) -> None:
    def run(names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert names == baseline.surgery.OUTPUTS
        (batch,) = feed.values()
        # The 900x700 image is centered on a 900-pixel square, then scaled up to the model input.
        assert batch.shape == (1, 3, 1024, 1024)
        np.testing.assert_allclose(batch[0, :, 0, 0], 114 / 255, rtol=1e-6)
        assert batch[0, 0, int((100 + 218) * 1024 / 900), int(432 * 1024 / 900)] == 1
        # A 64-pixel box centered on the stride-32 cell in row 16, column 16.
        heads = _heads(baseline)
        heads[2][0, :, 16, 16] = _distance_logits([1, 1, 1, 1])
        heads[5][0, 2, 16, 16] = 3.0
        heads[8][0, 0, 16, 16] = _angle_logit(0.25)
        return heads

    found = baseline.predict(SimpleNamespace(run=run), tmp_path, ["P0002.png"])

    center, side = 16.5 * 32 * 900 / 1024, 64 * 900 / 1024
    np.testing.assert_allclose(found["P0002.png"].boxes, [[center, center - 100, side, side, 0.25]], rtol=1e-6)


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
    # The second box is returned but not printed.
    rows = np.array([[344.0, 264.0, 64.0, 96.0, 0.0, 0.953, 2], [36.0, 36.0, 20.0, 20.0, 0.0, 0.12, 5]])
    pyneat_runners(lambda tile: [rows])

    assert inference.main(["--model-package-dir", str(model_package_dir), "--input", str(image)]) == 0

    (line,) = capsys.readouterr().out.splitlines()
    assert line == (
        "class=storage-tank score=0.953 box=[344.0, 264.0, 64.0, 96.0, 0.000] "
        "corners=376.0,312.0 376.0,216.0 312.0,216.0 312.0,312.0"
    )


def test_probiou_matches_the_bhattacharyya_closed_form(helpers: ModuleType) -> None:
    box = np.array([[50.0, 40.0, 12.0, 6.0, 0.0]])
    # Equal covariances leave only the mean term: D = dx^2 / (8 * w^2 / 12) = 1/6 for dx = 4.
    shifted = box + [4.0, 0, 0, 0, 0]

    np.testing.assert_allclose(helpers._probiou(box, shifted), [[1 - math.sqrt(1 - math.exp(-1 / 6))]], atol=1e-6)
    assert helpers._probiou(box, box)[0, 0] > 0.999
    assert helpers._probiou(box, box + [500.0, 0, 0, 0, 0])[0, 0] < 1e-3


def test_probiou_is_symmetric_and_turns_with_the_boxes(helpers: ModuleType) -> None:
    rng = np.random.default_rng(1)
    first = np.column_stack([rng.uniform(0, 50, (6, 2)), rng.uniform(2, 20, (6, 2)), rng.uniform(-1.5, 1.5, 6)])
    second = np.column_stack([rng.uniform(0, 50, (4, 2)), rng.uniform(2, 20, (4, 2)), rng.uniform(-1.5, 1.5, 4)])

    def turned(boxes: np.ndarray, angle: float) -> np.ndarray:
        cos, sin = math.cos(angle), math.sin(angle)
        x, y = boxes[:, 0], boxes[:, 1]
        return np.column_stack([x * cos - y * sin, x * sin + y * cos, boxes[:, 2:4], boxes[:, 4] + angle])

    overlaps = helpers._probiou(first, second)
    np.testing.assert_allclose(overlaps, helpers._probiou(second, first).T, atol=1e-9)
    np.testing.assert_allclose(overlaps, helpers._probiou(turned(first, 0.7), turned(second, 0.7)), atol=1e-6)


@pytest.mark.parametrize("block", [256, 2], ids=["one-block", "across-blocks"])
def test_fast_nms_lets_a_dropped_box_still_drop_others(
    block: int, monkeypatch: pytest.MonkeyPatch, helpers: ModuleType
) -> None:
    # Box 2 overlaps box 1, which overlaps box 0, but box 0 does not reach box 2. Greedy NMS would keep 1, 0 and 3.
    # In blocks of two, box 0 is dropped by box 2 from the block before it.
    boxes = np.array([[8.0, 0, 10, 10, 0], [0, 0, 10, 10, 0], [4, 0, 10, 10, 0], [40, 0, 10, 10, 0]])
    overlaps = helpers._probiou(boxes, boxes)
    assert overlaps[1, 0] < helpers.MERGE_IOU <= min(overlaps[1, 2], overlaps[2, 0])
    monkeypatch.setattr(helpers, "MERGE_BLOCK", block)

    assert helpers._fast_nms(boxes, np.array([0.7, 0.9, 0.8, 0.1]), helpers.MERGE_IOU).tolist() == [1, 3]


def test_merge_suppresses_overlaps_within_a_class_only(helpers: ModuleType) -> None:
    detections = np.array(
        [
            [1.0, 0, 10, 10, 0, 0.7, 4],
            [0.0, 0, 10, 10, 0, 0.9, 1],
            [1.0, 0, 10, 10, 0, 0.8, 1],
        ]
    )

    np.testing.assert_array_equal(helpers.merge(detections), detections[[1, 0]])
    assert helpers.merge(detections[:0]).shape == (0, 7)


def test_corners_follow_ultralytics_point_order(inference: ModuleType) -> None:
    boxes = np.array([[10.0, 20.0, 4.0, 2.0, 0.0], [0.0, 0.0, 4.0, 2.0, math.pi / 2]])

    np.testing.assert_allclose(
        inference.Yolo11nObb.corners(boxes),
        [[[12, 21], [12, 19], [8, 19], [8, 21]], [[-1, 2], [1, 2], [1, -2], [-1, -2]]],
        atol=1e-12,
    )


def test_ground_truth_reads_classes_and_difficult_flags(helpers: ModuleType, inference: ModuleType) -> None:
    content = b"imagesource:GoogleEarth\ngsd:0.1\n0 0 4 0 4 2 0 2 ship 1\n1 1 3 1 3 3 1 3 swimming-pool 0\n"

    polygons, labels, difficult = helpers.ground_truth(content, inference.CLASSES)

    np.testing.assert_array_equal(polygons[0], [[0, 0], [4, 0], [4, 2], [0, 2]])
    assert labels.tolist() == [1, 14] and difficult.tolist() == [True, False]


@NEEDS_SHAPELY
def test_best_overlaps_pick_the_first_of_equal_truths(helpers: ModuleType) -> None:
    square = np.array([[0.0, 0], [2, 0], [2, 2], [0, 2]])
    truths = np.stack([square + [1, 0], square - [1, 0], square + [10, 0]])
    detections = np.stack([square, square + [10, 0], square + [50, 0]])

    best, index = helpers.best_overlaps(detections, truths)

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

    # Recall reaches 0.5 at precision 1 and 1.0 at precision 0.5. The difficult match counts neither way.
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
        # The plane is found exactly. The ship box is shifted 6 pixels, IoU 240 / 360.
        "P0001.jpg": _detections(inference, [[115.0, 105, 30, 10, 0, 0.9, 0]]),
        "P0002.jpg": _detections(inference, [[221.0, 205, 30, 10, 0, 0.8, 1], [221.0, 205, 30, 10, 0, 0.7, 2]]),
    }

    metrics, class_ap50 = accuracy.score(detections, tmp_path)

    # The ship clears 0.50 to 0.65, four of the ten thresholds. The unlabelled third class is not averaged.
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


def _decoded(rows: np.ndarray) -> SimpleNamespace:
    """Core's oriented-box result for rows [x, y, w, h, angle, score, class]."""
    fields = {"geometry": rows[:, :5], "scores": rows[:, 5], "class_ids": rows[:, 6].astype(np.int32)}
    return SimpleNamespace(
        **{name: SimpleNamespace(to_numpy=lambda *, copy, v=values: v) for name, values in fields.items()}
    )


def test_predict_stops_on_a_lost_result(
    pyneat_runners: Callable, load_script: Callable[[str], ModuleType], build_mpk: Path, tmp_path: Path
) -> None:
    cv2 = pytest.importorskip("cv2")
    # The second window's pull returns no tensors, as one that timed out does.
    pyneat_runners(lambda tile: [] if tile[0, 0, 0] == 255 else [np.zeros((0, 7))])
    accuracy, inference = load_script("accuracy"), load_script("inference")
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[0, 256] = 255
    assert cv2.imwrite(str(tmp_path / "P0001.png"), frame)
    accuracy.pyneat.decode_obb = lambda outputs: [_decoded(outputs[0].to_numpy(copy=False))]

    with (
        inference.Yolo11nObb(build_mpk.parent) as model,
        pytest.raises(RuntimeError, match=r"P0001.png.*origin=\(256, 0\)"),
    ):
        accuracy.predict(model, tmp_path, ["P0001.png"])


def test_infer_runs_one_720p_frame_whole(
    monkeypatch: pytest.MonkeyPatch,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    build_mpk: Path,
) -> None:
    runners = pyneat_runners(lambda frame: [np.array([[640.0, 360, 64, 32, 0.25, 0.9, 2]])])
    inference = load_script("inference")
    inference.pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "INT8"

    monkeypatch.setattr(inference.pyneat, "decode_obb", lambda outputs: [_decoded(outputs[0].to_numpy(copy=False))])
    frame = np.zeros((720, 1280, 3), np.uint8)

    with inference.Yolo11nObb(build_mpk.parent) as model:
        assert model.uses_cpu_letterbox is False
        found = model.infer(frame)
        with pytest.raises(ValueError, match="exceeds the configured 1280x720"):
            model.infer(np.zeros((721, 1280, 3), np.uint8))

    preprocess = inference.pyneat.ModelOptions.return_value.preprocess
    assert (preprocess.input_max_width, preprocess.input_max_height) == (1280, 720)
    ((image,),) = runners[0].inputs
    np.testing.assert_array_equal(image, frame)
    np.testing.assert_array_equal(found.boxes, [[640, 360, 64, 32, 0.25]])


def test_bf16_infer_letterboxes_720p_and_unletterboxes_detections(
    monkeypatch: pytest.MonkeyPatch,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    build_mpk: Path,
) -> None:
    pytest.importorskip("cv2")
    # 720p box (400, 200, 80, 40, 0.25) maps to 1024x1024 canvas box (320, 384, 64, 32, 0.25) with gain=0.8, top=224.
    runners = pyneat_runners(lambda canvas: [np.array([[320.0, 384.0, 64.0, 32.0, 0.25, 0.9, 2]])])
    inference = load_script("inference")
    inference.pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "EVXX_BFLOAT16"
    monkeypatch.setattr(inference.pyneat, "decode_obb", lambda outputs: [_decoded(outputs[0].to_numpy(copy=False))])
    frame = np.zeros((720, 1280, 3), np.uint8)

    with inference.Yolo11nObb(build_mpk.parent) as model:
        assert model.uses_cpu_letterbox is True
        found = model.infer(frame)
        with pytest.raises(ValueError, match="exceeds the configured 1280x720"):
            model.infer(np.zeros((721, 1280, 3), np.uint8))

    preprocess = inference.pyneat.ModelOptions.return_value.preprocess
    assert (preprocess.input_max_width, preprocess.input_max_height) == (1024, 1024)
    ((canvas,),) = runners[0].inputs
    assert canvas.shape == (1024, 1024, 3)
    assert (canvas[:224] == 114).all() and (canvas[800:] == 114).all() and (canvas[224:800] == 0).all()
    np.testing.assert_allclose(found.boxes, [[400.0, 200.0, 80.0, 40.0, 0.25]], atol=1e-5)


def test_bf16_predictions_unletterbox_non_1024_dota_tiles(
    inference: ModuleType,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    model_package_dir: Path,
    tmp_path: Path,
    aerial_images: dict[str, np.ndarray],
) -> None:
    def detect_on_canvas(canvas: np.ndarray) -> list[np.ndarray]:
        ys, xs = np.nonzero(canvas[:, :, 0] > 127)
        if not len(xs):
            return [np.zeros((0, 7))]
        left, top, right, bottom = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        score = 0.5 + 0.4 * left / canvas.shape[1]
        return [np.array([[(left + right) / 2, (top + bottom) / 2, right - left, bottom - top, 0.25, score, 2]])]

    runners = pyneat_runners(detect_on_canvas)
    inference.pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "EVXX_BFLOAT16"
    accuracy = load_script("accuracy")

    with inference.Yolo11nObb(model_package_dir, max_frame_width=1024, max_frame_height=1024) as model:
        assert model.uses_cpu_letterbox is True
        found, tiles, _ = accuracy.predict(model, tmp_path, list(aerial_images))
        # Exact subpixel un-letterboxing on an upscaled 900x900 tile (P0002) and 61x61 tile (P0004).
        for size in (900, 61):
            gain = 1024 / size
            exact = model.detections(
                [_HostArray(np.array([[20.0 * gain, 15.0 * gain, 12.0 * gain, 8.0 * gain, 0.25, 0.9, 2]]))],
                width=size,
                height=size,
            )
            np.testing.assert_allclose(exact.boxes, [[20.0, 15.0, 12.0, 8.0, 0.25]], atol=1e-5)

    queued = [canvas for (canvas,) in runners[0].inputs]
    assert tiles == len(queued) == 2 + 1 + 1 + 1 + 2 + 2
    assert all(canvas.shape == (1024, 1024, 3) for canvas in queued)
    empty = found.pop("P0006.png")
    assert (empty.boxes.shape, empty.corners.shape, empty.scores.shape) == ((0, 5), (0, 4, 2), (0,))
    for name in found:
        x, y, w, h = LAYOUTS[name][1]
        atol = 1.0 if name in {"P0002.png", "P0004.png"} else 1e-5
        np.testing.assert_allclose(found[name].boxes, [[x + w / 2, y + h / 2, w, h, 0.25]], atol=atol)
        assert found[name].class_ids.tolist() == [2] and found[name].class_ids.dtype == np.int64


def test_cli_pads_a_frame_whose_letterbox_would_scale_its_sides_differently(
    monkeypatch: pytest.MonkeyPatch,
    pyneat_runners: Callable,
    load_script: Callable[[str], ModuleType],
    build_mpk: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    # 768 * 1024 / 1366 is not a whole number, and Neat decodes rotated boxes only with one scale for both sides.
    image = np.random.default_rng(0).integers(0, 256, (768, 1366, 3), np.uint8)
    path = tmp_path / "aerial.png"
    assert cv2.imwrite(str(path), image[:, :, ::-1])
    runners = pyneat_runners(lambda frame: [np.array([[640.0, 360, 64, 32, 0.0, 0.9, 2]])])
    inference = load_script("inference")
    inference.pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "INT8"
    monkeypatch.setattr(inference.pyneat, "decode_obb", lambda outputs: [_decoded(outputs[0].to_numpy(copy=False))])

    assert inference.main(["--model-package-dir", str(build_mpk.parent), "--input", str(path)]) == 0

    ((frame,),) = runners[0].inputs
    assert frame.shape == (1366, 1366, 3)
    np.testing.assert_array_equal(frame[:768], image)
    assert (frame[768:] == 114).all()
    preprocess = inference.pyneat.ModelOptions.return_value.preprocess
    assert (preprocess.input_max_width, preprocess.input_max_height) == (1366, 1366)
    assert "box=[640.0, 360.0, 64.0, 32.0, 0.000]" in capsys.readouterr().out
