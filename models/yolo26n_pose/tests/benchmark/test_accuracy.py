from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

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


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("rejected push", r"the runner rejected .*'id': 1"),
        ("no result", r"no result for .*'id': 1"),
        ("other image size", "decodes to .16, 16., annotated as .16, 20."),
    ],
)
def test_a_failed_frame_stops_accuracy_and_closes_the_runner(
    inference: ModuleType,
    load_script: Callable[[str], ModuleType],
    package: Path,
    tmp_path: Path,
    failure: str,
    message: str,
) -> None:
    runner = MagicMock()
    runner.push.return_value = failure != "rejected push"
    runner.pull.return_value = None
    sys.modules["pyneat"].Model.return_value.build.side_effect = lambda *args, **options: runner
    accuracy = load_script("accuracy")
    records = write_images(tmp_path / "val2017", (16, 16, 1), (16, 16, 2))
    if failure == "other image size":
        records[1]["width"] = 20

    with inference.Yolo26nPose(package) as model, pytest.raises((RuntimeError, ValueError), match=message):
        accuracy.predict(model, tmp_path / "val2017", records, 1)

    runner.close.assert_called_once_with()


def test_baseline_decodes_heads_as_the_native_decoder_does(load_script: Callable[[str], ModuleType]) -> None:
    baseline = load_script("baseline_accuracy")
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

    people = baseline.decode_people([*boxes, *logits, *keypoints], 500, 373)

    # The 500x373 image scales by 1.28 to 477.44 rows, which Neat's decoder centers under 81.28 rows of padding.
    np.testing.assert_allclose(people.boxes, [[244, 105, 294, 180], [238, 174, 288, 224]])
    np.testing.assert_allclose(people.scores, [1 / (1 + np.exp(-3)), 0.5])
    np.testing.assert_allclose(people.keypoints[0, :3], [[269, 105, 0.5], [256, 0, 0.5], [500, 130, 0.5]])
    np.testing.assert_allclose(people.keypoints[1], [[263, 199, 0.5]] * 17)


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


def test_int8_build_uses_native_letterbox(inference: ModuleType, package: Path) -> None:
    sys.modules["pyneat"].Model.return_value.preprocess_requirements.return_value.output_dtype = "INT8"
    frame = np.zeros((720, 1280, 3), np.uint8)

    with inference.Yolo26nPose(package) as model:
        assert not model.uses_cpu_letterbox
        tensor = model.frame_tensor(frame)

    preprocess = sys.modules["pyneat"].ModelOptions.return_value.preprocess
    assert (preprocess.input_max_width, preprocess.input_max_height) == (1280, 720)
    assert tensor.array.shape == (720, 1280, 3)


def test_bf16_build_cpu_letterboxes_and_unletterboxes_people(
    pyneat_runners: Callable, load_script: Callable[[str], ModuleType], package: Path
) -> None:
    pytest.importorskip("cv2")
    # 1280x720 -> 640x360 scaled by 0.5 with 140 px gray bars top and bottom.
    # A person at [200, 100, 600, 500] in 720p pixels sits at [100, 190, 300, 390] on the 640x640 canvas.
    canvas_boxes = np.array([[100.0, 190.0, 300.0, 390.0, 0.9, 0.0]], np.float32)
    canvas_kpts = np.array([[[150.0 + index * 5, 240.0 + index * 5, index / 16] for index in range(17)]], np.float32)
    runners = pyneat_runners(lambda canvas: [canvas_boxes.copy(), canvas_kpts.copy()])
    pyneat = sys.modules["pyneat"]
    pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "EVXX_BFLOAT16"
    clamp_calls: list[tuple[int, int]] = []

    def decode_pose(outputs: list[Any], *, clamp_to: tuple[int, int], strict: bool) -> list[SimpleNamespace]:
        clamp_calls.append(clamp_to)
        return [SimpleNamespace(boxes=outputs[0], keypoints=outputs[1])]

    pyneat.decode_pose.side_effect = decode_pose
    inference = load_script("inference")
    frame = np.full((720, 1280, 3), 42, np.uint8)

    with inference.Yolo26nPose(package) as model:
        assert model.uses_cpu_letterbox
        people = model.infer(frame)

    preprocess = pyneat.ModelOptions.return_value.preprocess
    assert (preprocess.input_max_width, preprocess.input_max_height) == (640, 640)
    ((canvas,),) = runners[0].inputs
    assert canvas.shape == (640, 640, 3)
    assert (canvas[:140] == 114).all() and (canvas[500:] == 114).all()
    assert (canvas[140:500] == 42).all()
    assert clamp_calls == [(640, 640)]
    np.testing.assert_allclose(people.boxes, [[200.0, 100.0, 600.0, 500.0]], atol=1e-5)
    expected_kpts = np.array(
        [[[300.0 + index * 10, 200.0 + index * 10, index / 16] for index in range(17)]],
        np.float32,
    )
    np.testing.assert_allclose(people.keypoints, expected_kpts, atol=1e-5)
    assert people.boxes.dtype == np.float32 and people.keypoints.dtype == np.float32


def test_bf16_queued_accuracy_matches_synchronous_infer(
    pyneat_runners: Callable, load_script: Callable[[str], ModuleType], package: Path, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    pyneat_runners(people_for)
    pyneat = sys.modules["pyneat"]
    pyneat.Model.return_value.preprocess_requirements.return_value.output_dtype = "EVXX_BFLOAT16"
    pyneat.decode_pose.side_effect = lambda outputs, clamp_to, strict: [
        SimpleNamespace(boxes=outputs[0], keypoints=outputs[1])
    ]
    inference, accuracy = load_script("inference"), load_script("accuracy")
    records = write_images(tmp_path / "val2017", (320, 640, 1), (640, 320, 2))

    with inference.Yolo26nPose(package) as model:
        assert model.uses_cpu_letterbox
        detections, _ = accuracy.predict(model, tmp_path / "val2017", records, 1)
        expected = []
        for record in records:
            image = accuracy.decode_image((tmp_path / "val2017" / record["file_name"]).read_bytes())
            expected += accuracy.coco_results(model.infer(image), record["id"], 1)

    assert detections == expected
