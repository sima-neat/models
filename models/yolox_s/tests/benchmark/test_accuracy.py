from __future__ import annotations

import json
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


# Host checks for what the DevKit run cannot show: the scorer's settings and units, the queued loop matching
# infer(), a lost result, owned boxes with valid classes, and the standalone command on one image.


CATEGORIES = np.array([*range(1, 80), 90])


def boxes_for(frame: np.ndarray) -> list[np.ndarray]:
    """Decoded detections that depend on the frame: as many boxes as its first red value, sized to the frame."""
    height, width = frame.shape[:2]
    count = int(frame[0, 0, 0])
    boxes = np.array([[2, 4, width - 2, height - 4, count / 1024, 79]] * count, np.float32)

    return [boxes.reshape(count, 6)]


def assert_yolox_options(pyneat: MagicMock) -> None:
    """The class's Neat settings: BGR pixels from 0 to 255 letterboxed on gray 114, and YOLOX's COCO decoder limits."""
    options = pyneat.ModelOptions.return_value
    preprocess = options.preprocess
    assert preprocess.resize.mode == pyneat.ResizeMode.Letterbox
    assert (preprocess.color_convert.input_format, preprocess.color_convert.output_format) == (
        pyneat.PreprocessColorFormat.RGB,
        pyneat.PreprocessColorFormat.BGR,
    )
    assert preprocess.normalize.stddev == [1.0 / 255] * 3
    assert preprocess.normalize.has_explicit_stats is True
    assert (options.decode_type, options.decode_type_option) == (
        pyneat.BoxDecodeType.YoloX,
        pyneat.BoxDecodeTypeOption.Split3Interleaved,
    )
    assert (options.num_classes, options.top_k, options.score_threshold, options.nms_iou_threshold) == (
        80,
        1000,
        0.001,
        0.65,
    )


@pytest.fixture
def runners(pyneat_runners: Callable) -> Callable[..., list[Any]]:
    """The shared host runners, with RGB tensors and Neat's box decode passed through."""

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
    package = tmp_path / "yolox_s_w8a8"
    package.mkdir()
    (package / "yolox_s_w8a8_mpk.tar.gz").touch()
    return package


def test_accuracy_scores_native_detections_on_original_rgb(
    load_script: Callable[[str], ModuleType],
    runners: Callable,
    write_images: Callable,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = runners(boxes_for)
    accuracy = load_script("accuracy")
    # Eleven boxes on the first image, none on the second.
    records = write_images((32, 48, 11), (32, 48, 0))
    ground_truth = MagicMock()
    ground_truth.getImgIds.return_value = [record["id"] for record in records]
    ground_truth.loadImgs.return_value = records
    ground_truth.getCatIds.return_value = [90, *range(1, 80)]
    monkeypatch.setattr(accuracy, "COCO", MagicMock(return_value=ground_truth))
    scorer = MagicMock()
    scorer.params.maxDets = [1, 10, 100]
    scorer.stats_as_dict = dict.fromkeys(accuracy.METRICS.values(), 0.5)
    monkeypatch.setattr(accuracy, "COCOeval_faster", MagicMock(return_value=scorer))
    mpk = tmp_path / "yolox_s_w8a8_mpk.tar.gz"
    mpk.touch()
    output = tmp_path / "report"
    args = ["--mpk", f"model={mpk}", "--dataset", f"coco-2017-val={tmp_path}", "--output", str(output)]

    assert accuracy.main(args) == 0

    assert_yolox_options(sys.modules["pyneat"])
    # The frame reaches Neat in RGB order. Neat converts it to the BGR pixels YOLOX takes.
    np.testing.assert_array_equal(built[0].inputs[0][0], np.full((32, 48, 3), [11, 2, 1], np.uint8), strict=True)
    # Corners become COCO widths and heights, and class index 79 maps to the sorted sparse COCO category 90.
    # Low scores and more than ten rows stay.
    rows = ground_truth.loadRes.call_args.args[0]
    np.testing.assert_array_equal(rows, [[1, 2, 4, 44, 24, 11 / 1024, 90]] * 11)
    # The image without detections stays in the scored population.
    assert scorer.params.imgIds == [1, 2]
    report = json.loads((output / "model-report.json").read_text(encoding="utf-8"))
    dataset_report = report["datasets"]["coco-2017-val"]
    assert (dataset_report["evaluated_samples"], dataset_report["available_samples"]) == (2, 2)
    assert dataset_report["details"]["detections"] == 11


def test_queued_predictions_match_infer_through_the_partial_tail(
    load_script: Callable[[str], ModuleType], runners: Callable, write_images: Callable, package: Path
) -> None:
    runners(boxes_for)
    accuracy = load_script("accuracy")
    helpers = load_script("utils.accuracy_helpers")
    inference = load_script("inference")
    # Mixed geometry and an image without detections; five images fill the queue of four and leave a tail.
    records = write_images((32, 48, 1), (40, 24, 0), (20, 30, 7), (64, 16, 2), (33, 47, 5))
    image_dir = package.parent / "val2017"

    with inference.YoloxS(package) as model:
        rows, _ = accuracy.predict(model, image_dir, records, CATEGORIES)
        frames = [accuracy.decode_rgb((image_dir / record["file_name"]).read_bytes()) for record in records]
        expected = [
            helpers.coco_rows(model.infer(frame), record["id"], CATEGORIES) for record, frame in zip(records, frames)
        ]

    np.testing.assert_array_equal(rows, np.concatenate(expected), strict=True)
    assert np.unique(rows[:, 0]).tolist() == [1, 3, 4, 5]
    assert rows[0, 1:].tolist() == [2, 4, 44, 24, 1 / 1024, 90]


def test_predict_stops_on_a_lost_result(
    load_script: Callable[[str], ModuleType], runners: Callable, write_images: Callable, package: Path
) -> None:
    runners(lambda frame: [] if frame[0, 0, 0] == 2 else boxes_for(frame))
    accuracy, inference = load_script("accuracy"), load_script("inference")
    records = write_images((16, 16, 1), (16, 16, 2), (16, 16, 3))

    with inference.YoloxS(package) as model, pytest.raises(RuntimeError):
        accuracy.predict(model, package.parent / "val2017", records, CATEGORIES)


def test_infer_returns_owned_boxes_and_rejects_an_invalid_class(
    load_script: Callable[[str], ModuleType], runners: Callable, package: Path
) -> None:
    buffer = np.array([[5, 6, 70, 80, 0.5, 3]], np.float32)
    runners(lambda frame: [buffer])
    frame = np.zeros((32, 32, 3), np.uint8)

    with load_script("inference").YoloxS(package) as model:
        boxes = model.infer(frame)
        buffer.fill(0)  # The runner writes its next result into the same buffer.
        buffer[0, 5] = 80  # One past the last COCO class index.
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

    assert capsys.readouterr().out == "class=79 score=0.003 box=[2.0, 4.0, 1398.0, 796.0]\n" * 3
    np.testing.assert_array_equal(built[0].inputs[0][0][0, 0], [3, 2, 1])
