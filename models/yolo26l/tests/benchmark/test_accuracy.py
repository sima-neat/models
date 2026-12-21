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
    boxes = np.array([[2, 4, width - 2, height - 4, count / 1024, 79]] * count, np.float32)

    return [boxes.reshape(count, 6)]


@pytest.fixture
def runners(pyneat_runners: Callable) -> Callable[..., list[Any]]:
    """The shared host runners, with YOLO26l's RGB tensors and Neat's box decode passed through."""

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
            records.append({"id": image_id, "file_name": path.name})
        return records

    return write


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """An unzipped single-build download."""
    package = tmp_path / "yolo26l_w8a16"
    package.mkdir()
    (package / "yolo26l_w8a16_mpk.tar.gz").touch()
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
    calibration, inference = load_script("calibration"), load_script("inference")
    categories = np.array([*range(1, 80), 90])
    # Mixed geometry and an image without detections; five images fill the queue of four and leave a tail.
    records = write_images((32, 48, 1), (40, 24, 0), (20, 30, 7), (64, 16, 2), (33, 47, 5))
    image_dir = package.parent / "val2017"

    with inference.Yolo26l(package) as model:
        rows, _ = accuracy.predict(model, image_dir, records, categories)
        frames = [calibration.decode_image((image_dir / record["file_name"]).read_bytes()) for record in records]
        expected = [
            helpers.coco_rows(model.infer(frame), record["id"], categories) for record, frame in zip(records, frames)
        ]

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

    with inference.Yolo26l(package) as model, pytest.raises(RuntimeError):
        accuracy.predict(model, package.parent / "val2017", records, np.arange(80))


@pytest.mark.parametrize("invalid_class", [80, -1, 0.5])
def test_infer_returns_owned_boxes_and_rejects_an_invalid_class(
    invalid_class: float, load_script: Callable[[str], ModuleType], runners: Callable, package: Path
) -> None:
    buffer = np.array([[5, 6, 70, 80, 0.5, 3]], np.float32)
    runners(lambda frame: [buffer])
    frame = np.zeros((32, 32, 3), np.uint8)

    with load_script("inference").Yolo26l(package) as model:
        boxes = model.infer(frame)
        buffer.fill(0)  # The runner writes its next result into the same buffer.
        buffer[0, 5] = invalid_class  # Past the last COCO class index, negative, or fractional.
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
