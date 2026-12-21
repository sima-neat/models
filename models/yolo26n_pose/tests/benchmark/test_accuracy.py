from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    # model.yaml declares no sample, so the run scores all 2346 val2017 images with a labelled person.
    coco = accuracy["datasets"]["coco-2017-val"]
    assert coco["available_samples"] == coco["evaluated_samples"] == 2346


def test_scored_images_are_the_distinct_images_with_a_labelled_person(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    accuracy = load_script("accuracy")
    # COCO.dataset holds the loaded person_keypoints JSON. Image 5 has two labelled people and image 7 only an
    # unlabelled one.
    people = [(5, 17), (2, 3), (5, 1), (7, 0)]
    annotations = [{"image_id": image, "num_keypoints": labelled} for image, labelled in people]
    monkeypatch.setattr(accuracy, "SCORED_IMAGES", 2)

    assert accuracy.scored_image_ids(SimpleNamespace(dataset={"annotations": annotations})) == [2, 5]


# Host checks for what the DevKit run cannot show: the queued loop matching infer(), a lost result, the baseline's
# stand-in for Neat's pose decoder, and the standalone command a customer runs on one image.


def people_for(frame: np.ndarray) -> list[np.ndarray]:
    """Native boxes and keypoints that depend on the frame: as many people as its first red value, scoring 1/8 more
    each than the next. Keypoint k is at (k, height - 1) with visibility k / 16."""
    height, width = frame.shape[:2]
    count = int(frame[0, 0, 0])
    boxes = np.array([[2, 4, width - 2, height - 4, rank / 8, 0] for rank in range(count, 0, -1)], np.float32)
    points = np.array([[index, height - 1, index / 16] for index in range(17)], np.float32)

    return [boxes.reshape(count, 6), np.tile(points, (count, 1, 1))]


@pytest.fixture
def inference(pyneat_runners: Callable, load_script: Callable[[str], ModuleType]) -> ModuleType:
    """inference.py on the shared host runners, whose two outputs pass through Neat's pose decode."""
    pytest.importorskip("cv2")
    pyneat_runners(people_for)
    sys.modules["pyneat"].decode_pose.side_effect = lambda outputs, clamp_to, strict: [
        SimpleNamespace(boxes=outputs[0], keypoints=outputs[1])
    ]
    return load_script("inference")


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """An unzipped single-build download."""
    package = tmp_path / "yolo26n_pose_w16a16"
    package.mkdir()
    (package / "yolo26n_pose_w16a16_mpk.tar.gz").touch()
    return package


def write_images(directory: Path, *shapes: tuple[int, int, int]) -> list[dict]:
    """Write one PNG per (height, width, red value) and return its COCO image records, with IDs from 1."""
    cv2 = pytest.importorskip("cv2")
    directory.mkdir()
    records = []
    for image_id, (height, width, red) in enumerate(shapes, start=1):
        name = f"{image_id:012d}.png"
        assert cv2.imwrite(str(directory / name), np.full((height, width, 3), [1, 2, red], np.uint8))
        records.append({"id": image_id, "file_name": name, "width": width, "height": height})
    return records


def test_queued_accuracy_predicts_each_image_as_synchronous_infer(
    inference: ModuleType, load_script: Callable[[str], ModuleType], package: Path, tmp_path: Path
) -> None:
    accuracy = load_script("accuracy")
    # Mixed geometry, an image without people, and one image past the queue depth of four.
    records = write_images(tmp_path / "val2017", (32, 48, 1), (40, 24, 0), (20, 30, 7), (64, 16, 2), (33, 47, 5))

    with inference.Yolo26nPose(package) as model:
        detections, _ = accuracy.predict(model, tmp_path / "val2017", records, 1)
        expected = []
        for record in records:
            image = accuracy.decode_image((tmp_path / "val2017" / record["file_name"]).read_bytes())
            expected += accuracy.coco_results(model.infer(image), record["id"], 1)

    assert detections == expected
    assert [row["image_id"] for row in detections] == [1] + [3] * 7 + [4] * 2 + [5] * 5
    first = detections[0]
    assert (first["bbox"], first["score"]) == ([2, 4, 44, 24], 0.125)
    assert first["keypoints"][3:6] == [1, 31, 1 / 16]


def test_lost_result_stops_accuracy(
    inference: ModuleType, load_script: Callable[[str], ModuleType], package: Path, tmp_path: Path
) -> None:
    sys.modules["pyneat"].Model.return_value.build.side_effect = lambda *args, **options: SimpleNamespace(
        push=lambda tensors: True, pull=lambda timeout_ms: None, close_input=lambda: None, close=lambda: None
    )
    accuracy = load_script("accuracy")
    records = write_images(tmp_path / "val2017", (16, 16, 1), (16, 16, 2))

    with inference.Yolo26nPose(package) as model, pytest.raises(RuntimeError, match="no result for image 1"):
        accuracy.predict(model, tmp_path / "val2017", records, 1)


def test_baseline_decodes_heads_as_the_native_decoder_does() -> None:
    from model_report import boxdecode

    boxes, logits, keypoints = (
        [np.zeros((1, channels, size, size), np.float32) for size in (80, 40, 20)] for channels in (4, 1, 51)
    )
    for head in logits:
        head[:] = -20.0
    # Stride 16, row 15, column 20: distances of 1, 2, 3 and 4 cells around (20.5, 15.5) give (312, 216, 376, 312).
    boxes[1][0, :, 15, 20] = [1, 2, 3, 4]
    logits[1][0, 0, 15, 20] = 3.0
    # Offsets in cells and a visibility logit: one point inside the image, one above it and one right of it.
    keypoints[1][0, :9, 15, 20] = [1, -2, 0, 0, -20, 0, 20, 0, 0]
    # A weaker person at stride 32 shows that each box keeps its own cell's keypoints.
    boxes[2][0, :, 10, 10] = 1
    logits[2][0, 0, 10, 10] = 0.0

    rows, points = boxdecode.decode_pose(boxes, logits, keypoints, (8, 16, 32), boxdecode.Selection(300, 0.001))
    people = boxdecode.restore(rows, 640, 500, 373)
    points = boxdecode.restore_keypoints(points, 640, 500, 373)

    # The 500x373 image scales by 1.28 to 477.44 rows, which Neat's decoder centers under 81.28 rows of padding.
    np.testing.assert_allclose(people, [[244, 105, 294, 180, 1 / (1 + np.exp(-3)), 0], [238, 174, 288, 224, 0.5, 0]])
    np.testing.assert_allclose(points[0, :3], [[269, 105, 0.5], [256, 0, 0.5], [500, 130, 0.5]])
    np.testing.assert_allclose(points[1], [[263, 199, 0.5]] * 17)


def test_cli_prints_confident_people_in_image_pixels(
    inference: ModuleType, package: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A frame above the 1280x720 default. Two people score 0.25 and 0.125, and only the first is confident enough.
    (record,) = write_images(tmp_path / "images", (800, 1400, 2))
    image = tmp_path / "images" / record["file_name"]

    assert inference.main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    (line,) = capsys.readouterr().out.splitlines()
    detection, points = line.split(" keypoints=")
    assert detection == "score=0.250 box=[2.0, 4.0, 1398.0, 796.0]"
    assert points.split() == [f"{index}.0,799.0,{index / 16:.2f}" for index in range(17)]
