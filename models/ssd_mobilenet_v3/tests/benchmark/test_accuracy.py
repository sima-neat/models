from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["coco-2017-val"]["evaluated_samples"] == 5000


# Host checks for what the DevKit run cannot show: the queued loop matching infer(), a lost result, owned boxes
# with invalid class indices rejected, and the standalone command a customer runs on one image.


def boxes_for(frame: np.ndarray) -> list[np.ndarray]:
    """Decoded detections that depend on the frame: as many boxes as its first red value, sized to the frame."""
    height, width = frame.shape[:2]
    count = int(frame[0, 0, 0])
    boxes = np.array([[2, 4, width - 2, height - 4, count / 1024, 90]] * count, np.float32)

    return [boxes.reshape(count, 6)]


@pytest.fixture
def runners(pyneat_runners: Callable) -> Callable[..., list[Any]]:
    """The shared host runners, with SSD-MobileNet V3's RGB tensors and Neat's box decode passed through."""

    def running(predict: Callable[..., list[Any]]) -> list[Any]:
        built = pyneat_runners(predict)
        pyneat = sys.modules["pyneat"]
        pyneat.decode_bbox.side_effect = lambda outputs, strict: outputs
        return built

    return running


@pytest.fixture
def write_images(tmp_path: Path) -> Callable[..., list[dict]]:
    """Write one PNG per (height, width, red value) and return COCO image records numbered from 1."""
    cv2 = pytest.importorskip("cv2")
    image_dir = tmp_path / "val2017"
    image_dir.mkdir()

    def write(*shapes: tuple[int, int, int]) -> list[dict]:
        records = []
        for image_id, (height, width, red) in enumerate(shapes, start=1):
            path = image_dir / f"{image_id:012d}.png"
            rgb = np.full((height, width, 3), [red, 2, 1], np.uint8)
            assert cv2.imwrite(str(path), rgb[:, :, ::-1])
            records.append({"id": image_id, "file_name": path.name, "width": width, "height": height})
        return records

    return write


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """An unzipped single-build download."""
    package = tmp_path / "ssd_mobilenet_v3_w8a8"
    package.mkdir()
    (package / "ssd_mobilenet_v3_w8a8_mpk.tar.gz").touch()
    return package


def test_queued_predictions_match_infer_through_the_partial_tail(
    load_script: Callable[[str], ModuleType],
    runners: Callable,
    write_images: Callable,
    package: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runners(boxes_for)
    accuracy = load_script("accuracy")
    helpers = load_script("utils.accuracy_helpers")
    inference = load_script("inference")
    # Mixed geometry and an image without detections; five images fill the queue of four and leave a tail.
    records = write_images((32, 48, 1), (40, 24, 0), (20, 30, 7), (64, 16, 2), (33, 47, 5))
    image_dir = package.parent / "val2017"

    with inference.SsdMobilenetV3(package) as model:
        rows, _ = accuracy.predict(model, image_dir, records)
        frames = [accuracy.read_rgb(image_dir / record["file_name"], record) for record in records]
        expected = [helpers.coco_rows(model.infer(frame), record["id"]) for record, frame in zip(records, frames)]

    np.testing.assert_array_equal(rows, np.concatenate(expected), strict=True)
    assert np.unique(rows[:, 0]).tolist() == [1, 3, 4, 5]
    assert rows[0, 1:].tolist() == [2, 4, 44, 24, 1 / 1024, 90]

    scorer = MagicMock()
    scorer.params.maxDets = [1, 10, 100]
    scorer.stats_as_dict = dict.fromkeys(accuracy.METRICS.values(), 0.5)
    monkeypatch.setattr(accuracy, "COCOeval_faster", MagicMock(return_value=scorer))
    accuracy.evaluate(MagicMock(), rows, [record["id"] for record in records])
    # Image 2 has no detections and still counts against recall.
    assert scorer.params.imgIds == [1, 2, 3, 4, 5]


def test_predict_stops_on_a_lost_result(
    load_script: Callable[[str], ModuleType], runners: Callable, write_images: Callable, package: Path
) -> None:
    runners(lambda frame: [] if frame[0, 0, 0] == 2 else boxes_for(frame))
    accuracy, inference = load_script("accuracy"), load_script("inference")
    records = write_images((16, 16, 1), (16, 16, 2), (16, 16, 3))

    with inference.SsdMobilenetV3(package) as model, pytest.raises(RuntimeError):
        accuracy.predict(model, package.parent / "val2017", records)


@pytest.mark.parametrize("invalid_class", [91, 0])
def test_infer_returns_owned_boxes_and_rejects_an_invalid_class(
    invalid_class: float, load_script: Callable[[str], ModuleType], runners: Callable, package: Path
) -> None:
    buffer = np.array([[5, 6, 70, 80, 0.5, 3]], np.float32)
    runners(lambda frame: [buffer])
    frame = np.zeros((32, 32, 3), np.uint8)

    with load_script("inference").SsdMobilenetV3(package) as model:
        boxes = model.infer(frame)
        buffer.fill(0)  # The runner writes its next result into the same buffer.
        buffer[0, 5] = invalid_class  # Past the last COCO category ID, or the background.
        with pytest.raises(RuntimeError):
            model.infer(frame)

    np.testing.assert_array_equal(boxes, [[5, 6, 70, 80, 0.5, 3]])


def test_inference_cli_prints_detections_for_an_image_above_720p(
    load_script: Callable[[str], ModuleType],
    runners: Callable,
    write_images: Callable,
    package: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    built = runners(boxes_for)
    (record,) = write_images((800, 1400, 3))
    image = package.parent / "val2017" / record["file_name"]

    assert load_script("inference").main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    assert capsys.readouterr().out == "class=90 score=0.003 box=[2.0, 4.0, 1398.0, 796.0]\n" * 3
    np.testing.assert_array_equal(built[0].inputs[0][0][0, 0], [3, 2, 1])


def test_the_class_configures_the_ssd_decoder_on_a_stretched_frame(
    load_script: Callable[[str], ModuleType], runners: Callable, package: Path
) -> None:
    runners(boxes_for)
    inference, surgery = load_script("inference"), load_script("surgery")

    with inference.SsdMobilenetV3(package):
        options = sys.modules["pyneat"].ModelOptions.return_value

    assert inference.SsdMobilenetV3.NUM_CLASSES == surgery.CLASS_COUNT
    assert options.decode_type == sys.modules["pyneat"].BoxDecodeType.Ssd
    assert (options.top_k, options.score_threshold, options.nms_iou_threshold) == (300, 0.001, 0.55)
    assert options.preprocess.resize.mode == sys.modules["pyneat"].ResizeMode.Stretch
    assert (options.preprocess.normalize.mean, options.preprocess.normalize.stddev) == ([0.5] * 3, [0.5] * 3)


def test_read_rgb_stops_on_an_image_of_another_size(
    load_script: Callable[[str], ModuleType], write_images: Callable, tmp_path: Path
) -> None:
    (record,) = write_images((16, 24, 1))
    path = tmp_path / "val2017" / record["file_name"]

    with pytest.raises(SystemExit, match="is 24x16, but its annotations say 16x24"):
        load_script("accuracy").read_rgb(path, record | {"width": 16, "height": 24})


def test_baseline_decodes_one_class_per_anchor_onto_the_image(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    baseline, surgery = load_script("baseline_accuracy"), load_script("surgery")
    heads = [np.zeros(surgery.OUTPUT_SHAPES[name], np.float32) for name in surgery.OUTPUTS]
    boxes, logits = heads[2], heads[8]
    for head in heads[6:]:
        # Every anchor starts as background.
        head.reshape(1, -1, 91, *head.shape[2:])[:, :, 0] = 40
        head.reshape(1, -1, 91, *head.shape[2:])[:, :, 1:] = -40
    # The 5x5 grid's row 1, column 3 and third anchor, which is twice as wide as high.
    anchor = 2
    logits[0, anchor * 91 : (anchor + 1) * 91, 1, 3] = -40
    logits[0, anchor * 91 + 18, 1, 3] = 3
    logits[0, anchor * 91 + 44, 1, 3] = 2
    # Move the center by 0.1 of the anchor's height and by nothing in x.
    boxes[0, anchor * 4 + 1, 1, 3] = 1

    (best, *_) = baseline.decode(heads, width=1000, height=500)

    # The anchor is centered at (0.7, 0.3) and measures 0.5 * sqrt(2) by 0.5 / sqrt(2).
    height = 0.5 / 2**0.5
    top = (0.3 + 0.1 * height - height / 2) * 500
    left = (0.7 - height) * 1000
    np.testing.assert_allclose(best[:4], [left, top, 1000, top + height * 500], atol=1)
    # Category 18 beats 44, which the anchor drops.
    assert best[5] == 18
    assert 44 not in baseline.decode(heads, width=1000, height=500)[:, 5]
    assert sum(len(sizes) * grid**2 for sizes, grid in zip(baseline.PRIOR_SIZES, surgery.GRIDS)) == 3234


def test_baseline_anchors_match_the_source(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("onnxruntime")
    baseline = load_script("baseline_accuracy")
    # Widths and heights that TorchVision's DefaultBoxGenerator gives for this model, clipped to the input:
    # https://github.com/pytorch/vision/blob/824e8c8726b65fd9d5abdc9702f81c2b0c4c0dc8/torchvision/models/detection/anchor_utils.py
    first = [
        [0.2, 0.2],
        [0.2646, 0.2646],
        [0.2828, 0.1414],
        [0.1414, 0.2828],
        [0.3464, 0.1155],
        [0.1155, 0.3464],
    ]
    fourth = [
        [0.65, 0.65],
        [0.7211, 0.7211],
        [0.9192, 0.4596],
        [0.4596, 0.9192],
        [1, 0.3753],
        [0.3753, 1],
    ]

    np.testing.assert_allclose(baseline.PRIOR_SIZES[0], first, atol=1e-4)
    np.testing.assert_allclose(baseline.PRIOR_SIZES[3], fourth, atol=1e-4)
