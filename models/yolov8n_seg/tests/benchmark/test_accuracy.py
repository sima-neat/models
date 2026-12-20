from __future__ import annotations

import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["coco-2017-val"]["evaluated_samples"] == 5000


# Host checks of inference.py and performance.py live here beside the accuracy checks, as YOLO26n keeps them.


@pytest.fixture
def inference(pyneat_runners: Callable, load_script: Callable[[str], ModuleType]) -> ModuleType:
    pytest.importorskip("cv2")
    return load_script("inference")


@pytest.fixture
def accuracy_script(
    inference: ModuleType, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> ModuleType:
    module = load_script("accuracy")
    # Uncompressed RLEs stand in for faster_coco_eval's compressed ones.
    monkeypatch.setattr(module.mask_util, "frPyObjects", lambda rles, height, width: rles)
    # Threads stand in for the spawned decoder processes, which cannot see the PyNeat stand-in.
    monkeypatch.setattr(module, "ProcessPoolExecutor", lambda workers, mp_context: ThreadPoolExecutor(workers))
    return module


@pytest.fixture
def model_package_dir(tmp_path: Path) -> Path:
    """An extracted single-build package as the download ZIP lays it out."""
    package = tmp_path / "yolov8n_seg_w16a16"
    package.mkdir()
    (package / "yolov8n_seg_w16a16_mpk.tar.gz").touch()
    (package / "licenses").mkdir()
    return package


@pytest.fixture
def coco_images(tmp_path: Path) -> Callable[..., list[dict]]:
    """Write one PNG per (height, width, first channel) to tmp_path/val2017 and return COCO records with IDs from 1."""
    cv2 = pytest.importorskip("cv2")
    image_dir = tmp_path / "val2017"
    image_dir.mkdir()

    def write(*shapes: tuple[int, int, int]) -> list[dict]:
        records = []
        for image_id, (height, width, value) in enumerate(shapes, start=1):
            name = f"{image_id:012d}.png"
            assert cv2.imwrite(str(image_dir / name), np.full((height, width, 3), [1, 2, value], np.uint8))
            records.append({"id": image_id, "file_name": name, "width": width, "height": height})
        return records

    return write


def _board_outputs(inference: ModuleType) -> list[np.ndarray]:
    outputs = [np.zeros(shape, np.float32) for shape in inference.OUTPUT_SHAPES]
    for logits in outputs[3:6]:
        logits[:] = -20.0
    return outputs


def _one_hot_edges(distances: list[int]) -> np.ndarray:
    """Box edge distributions whose expected bins are exactly the given distances."""
    logits = np.full((4, 16), -50.0, np.float32)
    logits[range(4), distances] = 50.0
    return logits.ravel()


def _one_detection(inference: ModuleType, logit: float = 3.0) -> list[np.ndarray]:
    """Head outputs with one class-2 detection at the stride-16 anchor in row 15, column 20, centre (20.5, 15.5) cells.

    Its box is (312, 216, 376, 312) in the 640x640 input, and its mask is positive everywhere inside it.
    """
    outputs = _board_outputs(inference)
    # Distances are left, top, right, bottom, in cells.
    outputs[1][0, 15, 20] = _one_hot_edges([1, 2, 3, 4])
    outputs[4][0, 15, 20, 2] = logit
    outputs[7][0, 15, 20, 0] = 1.0
    outputs[9][..., 0] = 1.0
    return outputs


def _outputs_for(inference: ModuleType, prepared: np.ndarray) -> list[np.ndarray]:
    """The device's outputs: nothing for a black image, else one detection scored by its centre pixel."""
    value = float(prepared[320, 320, 0])
    if value == 0:
        return _board_outputs(inference)

    return _one_detection(inference, logit=value * 16 - 2)


def _rle_image(rle: dict) -> np.ndarray:
    """Expand an uncompressed column-major COCO RLE, background first."""
    height, width = rle["size"]
    values = np.repeat(np.arange(len(rle["counts"])) % 2, rle["counts"]).astype(bool)
    return values.reshape(width, height).T


def _full_mask(mask: Any, height: int, width: int) -> np.ndarray:
    image = np.zeros((height, width), bool)
    rows, columns = mask.pixels.shape
    image[mask.top : mask.top + rows, mask.left : mask.left + columns] = mask.pixels
    return image


def test_decode_maps_one_anchor_like_ultralytics(inference: ModuleType) -> None:
    outputs = _board_outputs(inference)
    # Stride 16, row 3, column 5: the anchor centre is (5.5, 3.5) cells. Distances are left, top, right, bottom.
    outputs[1][0, 3, 5] = _one_hot_edges([1, 2, 3, 4])
    outputs[4][0, 3, 5, [2, 7]] = [3.0, 0.0]

    segmentations = inference.Yolov8nSeg.decode(outputs, 640, 640)

    expected_box = [(5.5 - 1) * 16, (3.5 - 2) * 16, (5.5 + 3) * 16, (3.5 + 4) * 16]
    np.testing.assert_allclose(segmentations.boxes, [expected_box, expected_box], atol=1e-5)
    np.testing.assert_allclose(segmentations.scores, [1 / (1 + np.exp(-3.0)), 0.5], rtol=1e-6)
    assert segmentations.class_ids.tolist() == [2, 7]
    assert len(segmentations.masks) == 2


def test_nms_suppresses_overlaps_within_a_class_only(inference: ModuleType) -> None:
    outputs = _board_outputs(inference)
    # Two neighbouring stride-32 anchors predict nearly the same box for class 0. One also predicts class 1.
    for column, logit in ((5, 2.0), (6, 1.0)):
        outputs[2][0, 5, column] = _one_hot_edges([4, 4, 4, 4])
        outputs[5][0, 5, column, 0] = logit
    outputs[5][0, 5, 6, 1] = 0.5

    segmentations = inference.Yolov8nSeg.decode(outputs, 640, 640)

    assert np.round(segmentations.scores, 4).tolist() == [0.8808, 0.6225]
    assert segmentations.class_ids.tolist() == [0, 1]


def test_nms_offsets_classes_in_float32_like_ultralytics(inference: ModuleType) -> None:
    # These boxes overlap at IoU 0.700035. Ultralytics' float32 class offset rounds class 79's coordinates to 1/16
    # pixel, which keeps both. For class 0 the overlap stays above the threshold and NMS keeps one.
    corners = np.array([[100, 100, 200, 200], [100, 100, 200, 242.85]], np.float32)
    scores = np.array([0.9, 0.8], np.float32)

    for label, kept in ((79, 2), (0, 1)):
        offset = inference._class_aware(corners, np.full(2, label))
        assert len(inference._nms(offset, scores, 0.7, 300)) == kept


def test_decode_keeps_at_most_300_detections(inference: ModuleType) -> None:
    outputs = _board_outputs(inference)
    # Every stride-8 anchor predicts a separate small box for one class.
    outputs[0][:] = np.tile(_one_hot_edges([0, 0, 1, 1]), (80, 80, 1))
    outputs[3][0, :, :, 0] = 2.0

    segmentations = inference.Yolov8nSeg.decode(outputs, 640, 640)

    assert len(segmentations.boxes) == len(segmentations.masks) == 300


def test_mask_resize_follows_torch_bilinear_without_corner_alignment(inference: ModuleType) -> None:
    lower, upper, weight = inference._resize_sources(426, 333)

    position = np.clip((np.arange(333) + 0.5) * 426 / 333 - 0.5, 0, 425)
    np.testing.assert_allclose((1 - weight) * lower + weight * upper, position, atol=1e-4)


def test_crop_bounds_round_and_wrap_like_slices_below_fifty_masks_and_use_exact_bounds_above(
    inference: ModuleType,
) -> None:
    boxes = np.array([[10.4, 10.6, 100.5, 639.7], [-0.6, -0.4, 700.0, 50.2]])

    # Rounded slice ends: -0.6 rounds to -1, which a slice reads as 639.
    np.testing.assert_array_equal(inference._crop_bounds(boxes), [[10, 11, 100, 640], [639, 0, 640, 50]])
    many = np.repeat(boxes, 25, axis=0)
    np.testing.assert_array_equal(inference._crop_bounds(many)[[0, -1]], [[11, 11, 101, 640], [0, 0, 640, 51]])


def test_masks_cover_the_image_pixels_their_box_covers(inference: ModuleType) -> None:
    proto = np.ones((160, 160, 32), np.float32)
    # The second box lies entirely in the top padding of a 640x427 image's letterbox.
    boxes = np.array([[0.0, 0.0, 640.0, 640.0], [0.0, 0.0, 640.0, 50.0]])

    whole, padding = inference._instance_masks(proto, boxes, np.ones((2, 32)), 640, 427)

    assert (whole.left, whole.top, whole.pixels.shape) == (0, 0, (427, 640))
    assert whole.pixels.all() and not whole.pixels.flags.writeable
    assert padding.pixels.shape == (0, 0) and padding.pixels.dtype == np.bool_


def test_prepare_image_matches_the_calibration_letterbox(inference: ModuleType, load_script: Callable) -> None:
    cv2 = pytest.importorskip("cv2")
    calibration = load_script("calibration")
    rng = np.random.default_rng(0)
    for height, width in ((375, 500), (17, 900)):
        image = rng.integers(0, 256, (height, width, 3), np.uint8)
        ok, encoded = cv2.imencode(".png", image[:, :, ::-1])
        assert ok

        prepared = inference.Yolov8nSeg.prepare_image(image)

        np.testing.assert_array_equal(prepared, calibration.preprocess_image(encoded.tobytes()))
        assert prepared.shape == (640, 640, 3) and prepared.dtype == np.float32


def test_cli_prints_detections_above_the_display_score(
    inference: ModuleType,
    pyneat_runners: Callable,
    model_package_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), np.zeros((640, 640, 3), np.uint8))
    outputs = _one_detection(inference)
    # A second detection at score sigmoid(-2), about 0.12, is returned but not printed.
    outputs[3][0, 0, 0, 0] = -2.0
    pyneat_runners(lambda prepared: outputs)

    assert inference.main(["--model-package-dir", str(model_package_dir), "--input", str(image)]) == 0

    assert capsys.readouterr().out.splitlines() == [
        "class=2 score=0.953 box=[312.0, 216.0, 376.0, 312.0] mask_pixels=6144"
    ]


@pytest.mark.parametrize(("rows", "columns"), [((2, 6), (3, 8)), ((3, 7), (6, 9))])
def test_run_lengths_encode_column_major_with_background_first(
    accuracy_script: ModuleType, rows: tuple[int, int], columns: tuple[int, int]
) -> None:
    rng = np.random.default_rng(0)
    image = np.zeros((7, 9), dtype=bool)
    region = (slice(*rows), slice(*columns))
    image[region] = rng.random((rows[1] - rows[0], columns[1] - columns[0])) > 0.4
    # Runs that start the region and reach its end: the bottom row, before or at the image's last pixel.
    image[rows[0], columns[0]] = image[rows[1] - 1, columns[1] - 1] = True

    counts = accuracy_script.run_lengths(image[region], rows[0], columns[0], 7, 9)

    assert sum(counts) == 63 and all(counts[1:])
    np.testing.assert_array_equal(_rle_image({"size": [7, 9], "counts": counts}), image)
    assert accuracy_script.run_lengths(np.zeros((0, 0), bool), 0, 0, 7, 9) == [63]


def test_coco_results_keep_detections_above_the_threshold_with_xywh_boxes_categories_and_masks(
    inference: ModuleType, accuracy_script: ModuleType
) -> None:
    outputs = _one_detection(inference)
    # sigmoid(-6.5) is just above the 0.001 score threshold and sigmoid(-6.95) just below it.
    outputs[3][0, 0, 0, 5] = -6.5
    outputs[5][0, 0, 0, 9] = -6.95
    record = {"id": 42, "width": 640, "height": 480}
    categories = np.arange(80) + 1

    rows = accuracy_script.coco_results(outputs, record, categories)

    expected = inference.Yolov8nSeg.decode(outputs, 640, 480)
    assert [row["category_id"] for row in rows] == [3, 6]
    assert {row["image_id"] for row in rows} == {42}
    assert rows[0]["bbox"] == [312, 136, 64, 96]
    assert rows[1]["score"] == pytest.approx(1 / (1 + np.exp(6.5)))
    for row, mask in zip(rows, expected.masks, strict=True):
        np.testing.assert_array_equal(_rle_image(row["segmentation"]), _full_mask(mask, 480, 640))


def test_masks_and_boxes_include_images_without_detections_in_recall(
    inference: ModuleType,
    accuracy_script: ModuleType,
    pyneat_runners: Callable,
    coco_images: Callable[..., list[dict]],
    model_package_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mixed geometry, an empty prediction, a low score, and one image past the queue depth.
    records = coco_images((32, 48, 200), (40, 24, 0), (20, 30, 1), (64, 16, 90), (33, 47, 255))
    (mpk,) = model_package_dir.glob("*_mpk.tar.gz")
    categories = np.arange(80) + 1
    pyneat_runners(lambda prepared: _outputs_for(inference, prepared))

    truth = MagicMock()
    truth.getImgIds.return_value = [record["id"] for record in records]
    truth.getCatIds.return_value = categories
    truth.loadImgs.return_value = records
    monkeypatch.setattr(accuracy_script, "VAL2017_IMAGES", len(records))
    monkeypatch.setattr(accuracy_script, "COCO", lambda annotations: truth)
    scored = {}

    def scorer(ground_truth, results, iou_type, print_function):
        evaluator = MagicMock()
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.stats_as_dict = dict.fromkeys(accuracy_script.METRICS[iou_type].values(), 0.5)
        evaluator.evaluate.side_effect = lambda: scored.update({iou_type: evaluator.params.imgIds})
        return evaluator

    monkeypatch.setattr(accuracy_script, "COCOeval_faster", scorer)
    argv = ["--mpk", f"model={mpk}", "--dataset", f"coco-2017-val={tmp_path}", "--output", str(tmp_path / "report")]

    assert accuracy_script.main(argv) == 0

    # Image 2 has no detections, and both scorers still count it against recall.
    assert scored == {"segm": [1, 2, 3, 4, 5], "bbox": [1, 2, 3, 4, 5]}
    (detections,) = truth.loadRes.call_args.args
    assert [row["image_id"] for row in detections] == [1, 3, 4, 5]
    assert min(row["score"] for row in detections) < 0.25
    report = json.loads((tmp_path / "report" / "model-report.json").read_text())
    assert report["datasets"]["coco-2017-val"]["evaluated_samples"] == 5
    image_dir = tmp_path / "val2017"
    with inference.Yolov8nSeg(model_package_dir) as model:
        synchronous = []
        for record in records:
            image = accuracy_script.decode_image((image_dir / record["file_name"]).read_bytes())
            synchronous.append((record, model.infer(image)))
    rows = iter(detections)
    for record, segmentations in synchronous:
        for box, score, class_id, mask in zip(
            segmentations.boxes, segmentations.scores, segmentations.class_ids, segmentations.masks, strict=True
        ):
            row = next(rows)
            x1, y1, x2, y2 = box
            assert row["image_id"] == record["id"] and row["category_id"] == categories[class_id]
            assert row["bbox"] == [x1, y1, x2 - x1, y2 - y1] and row["score"] == score
            full = _full_mask(mask, record["height"], record["width"])
            np.testing.assert_array_equal(_rle_image(row["segmentation"]), full)
            assert full.any()
    assert next(rows, None) is None


# Per head, in MPK order: the int8 scale and zero point that the w8a8 MPK's heads carried on a DevKit, the scale
# rounded to float32. A head's value is (q - zero_point) * (1 / scale) in float32. Reciprocals that float32 cannot
# hold exactly tell this from (q - zero_point) / scale, and zero points far from 0 under codes over the whole int8
# range catch a lost sign or a subtraction that wraps in int8.
HEAD_QUANTIZATION = [
    (11.611654281616211, -66),
    (14.793754577636719, -56),
    (14.994807243347168, -50),
    (10.041162490844727, 127),
    (7.6545491218566895, 113),
    (6.485344886779785, 107),
    (50.658695220947266, 28),
    (60.27872085571289, 35),
    (54.01633071899414, 34),
    (45.97303009033203, -115),
]


def _int8_head(codes: np.ndarray, quant: tuple[float, int] | None) -> SimpleNamespace:
    """An MLA head as an mla_only run returns it: int8 codes and, unless quant is None, per-tensor metadata."""
    if quant is not None:
        scale, zero_point = quant
        quant = SimpleNamespace(scale=scale, zero_point=zero_point, axis=-1, scales=[scale], zero_points=[zero_point])
    return SimpleNamespace(
        to_numpy=lambda *, copy: codes.copy() if copy else codes, semantic=SimpleNamespace(quant=quant)
    )


def _head_codes(inference: ModuleType) -> list[np.ndarray]:
    """int8 codes over the whole range, with class logits at the int8 floor but for three detections, one too weak."""
    rng = np.random.default_rng(0)
    codes = [rng.integers(-128, 128, shape, dtype=np.int8) for shape in inference.OUTPUT_SHAPES]
    for logits in codes[3:6]:
        logits[:] = -128
    codes[3][0, 40, 40, 0] = 120
    codes[4][0, 15, 20, 2] = 127
    codes[5][0, 5, 5, 79] = 0
    return codes


def _dequantized(codes: list[np.ndarray]) -> list[np.ndarray]:
    """The float32 heads that the w16a16 route's decode() takes, from the board's dequantization."""
    return [
        (head.astype(np.float32) - np.float32(zero_point)) * (np.float32(1) / np.float32(scale))
        for head, (scale, zero_point) in zip(codes, HEAD_QUANTIZATION, strict=True)
    ]


def test_unknown_build_cannot_choose_the_head_type(inference: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "yolov8n_seg_unknown_mpk.tar.gz").touch()
    with pytest.raises(ValueError, match="original YOLOv8n Seg MPK filename"):
        inference.Yolov8nSeg(tmp_path)


def test_w8a8_stops_at_the_mla_and_decodes_its_int8_heads_like_the_float_heads(
    inference: ModuleType,
    accuracy_script: ModuleType,
    pyneat_runners: Callable,
    coco_images: Callable[..., list[dict]],
    tmp_path: Path,
) -> None:
    mpk = tmp_path / "yolov8n_seg_w8a8_mpk.tar.gz"
    mpk.touch()
    codes = _head_codes(inference)
    heads = [_int8_head(head, quant) for head, quant in zip(codes, HEAD_QUANTIZATION, strict=True)]
    pyneat = sys.modules["pyneat"]
    runner = SimpleNamespace(
        run=lambda tensors, timeout_ms: heads,
        push=lambda tensors: True,
        pull=lambda timeout_ms: SimpleNamespace(tensors=heads),
        close_input=lambda: None,
        close=lambda: None,
    )
    pyneat.Model.return_value.build.side_effect = lambda tensors, run_options=None: runner
    (record,) = coco_images((480, 640, 7))
    categories = np.arange(80) + 1

    with inference.Yolov8nSeg(tmp_path) as model:
        segmentations = model.infer(np.zeros((480, 640, 3), np.uint8))
        rows, _ = accuracy_script.predict(model, tmp_path / "val2017", [record], categories)

    path, options = pyneat.Model.call_args.args
    assert path == str(mpk) and options.inference_terminal.mla_only is True
    expected = inference.Yolov8nSeg.decode(_dequantized(codes), 640, 480)
    assert expected.class_ids.tolist() == [2, 0]
    for name in ("boxes", "scores", "class_ids"):
        assert getattr(segmentations, name).tobytes() == getattr(expected, name).tobytes()
    assert [(mask.left, mask.top) for mask in segmentations.masks] == [(mask.left, mask.top) for mask in expected.masks]
    for actual, wanted in zip(segmentations.masks, expected.masks, strict=True):
        np.testing.assert_array_equal(actual.pixels, wanted.pixels)
    assert rows == accuracy_script.coco_results(_dequantized(codes), record, categories)


@pytest.mark.parametrize("profile", ["w16a16", "w8a8"])
def test_performance_times_the_int8_heads_only_for_w8a8(
    profile: str,
    inference: ModuleType,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    performance = load_script("performance")
    monkeypatch.setattr(performance.model_report, "from_performance", lambda result, models, *, workload: workload)
    (tmp_path / f"yolov8n_seg_{profile}_mpk.tar.gz").touch()

    with inference.Yolov8nSeg(tmp_path) as segmenter:
        workload = performance.benchmark(segmenter, np.zeros((720, 1280, 3), np.uint8), "coco-2017-val 1.jpg")

    # The w8a8 MPK ends at the MLA, so its report must say the CPU dequantization is not timed.
    timed, untimed = workload.split("Not timed:")
    assert ("ending at its int8 heads" in timed) == (profile == "w8a8")
    assert ("CPU dequantization" in untimed) == (profile == "w8a8")
