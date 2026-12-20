from __future__ import annotations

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


# Host checks of inference.py live here, because tests.yaml skips the performance stage file. The saved report
# covers decoding and scoring; these cover what a customer's standalone use relies on and the score cannot show.


def _outputs(inference: ModuleType, score_logit: float | None = 3.0) -> list[np.ndarray]:
    """Head outputs with no person, or one person at the stride-16 anchor in row 15, column 20.

    That anchor's centre is (20.5, 15.5) cells, (328, 248) input pixels.
    """
    outputs = [np.zeros(shape, np.float32) for shape in inference.OUTPUT_SHAPES]
    for logits in outputs[3:6]:
        logits[:] = -20.0
    if score_logit is None:
        return outputs

    # Box distances are left, top, right, bottom in cells; keypoints are x, y offsets in cells and a visibility logit.
    outputs[1][0, 15, 20] = [1, 2, 3, 4]
    outputs[4][0, 15, 20, 0] = score_logit
    outputs[7][0, 15, 20, 0:3] = [1.0, -2.0, 0.0]
    outputs[7][0, 15, 20, 3:6] = [0.0, -20.0, 0.0]
    outputs[7][0, 15, 20, 6:9] = [20.0, 0.0, 0.0]
    return outputs


def _by_centre_pixel(inference: ModuleType) -> Callable[[np.ndarray], list[np.ndarray]]:
    """A device that finds no person in a black image, else one person scored by the input's centre pixel."""

    def predict(letterboxed: np.ndarray) -> list[np.ndarray]:
        value = float(letterboxed[320, 320, 0])
        return _outputs(inference, value * 16 - 2 if value else None)

    return predict


def _package(tmp_path: Path) -> Path:
    package = tmp_path / "yolo26m_pose_w16a16"
    package.mkdir()
    (package / "yolo26m_pose_w16a16_mpk.tar.gz").touch()
    return package


def _write_images(directory: Path, cv2: ModuleType, *shapes: tuple[int, int, int]) -> list[dict]:
    """Write one PNG per (height, width, red value) and return its COCO image records, with IDs from 1."""
    directory.mkdir()
    records = []
    for image_id, (height, width, red) in enumerate(shapes, start=1):
        name = f"{image_id:012d}.png"
        assert cv2.imwrite(str(directory / name), np.full((height, width, 3), [1, 2, red], np.uint8))
        records.append({"id": image_id, "file_name": name, "width": width, "height": height})
    return records


def test_people_map_back_through_the_letterbox_and_clip_to_the_image(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    inference = load_script("inference")
    runners = pyneat_runners(lambda letterboxed: _outputs(inference))
    image = np.full((373, 500, 3), 7, np.uint8)

    with inference.Yolo26mPose(_package(tmp_path)) as model:
        people = model.infer(image)

    # Measure the letterbox from the pixels the device received: 500 wide scales by 1.28 to 477 rows, padded with 81
    # rows above and the odd row below, as Ultralytics pads.
    (letterboxed,) = runners[0].inputs[0]
    rows = np.flatnonzero((letterboxed != np.float32(114) / 255).any(axis=(1, 2)))
    assert (rows[0], rows[-1] + 1) == (81, 558)
    np.testing.assert_allclose(people.boxes, [[312 / 1.28, 135 / 1.28, 376 / 1.28, 231 / 1.28]])
    # Keypoint 0 is inside the image; keypoint 1 lies above it and keypoint 2 right of it, so both are clipped.
    expected = [[344 / 1.28, 135 / 1.28, 0.5], [328 / 1.28, 0, 0.5], [500, 167 / 1.28, 0.5]]
    np.testing.assert_allclose(people.keypoints[0, :3], expected)


def test_queued_accuracy_predicts_each_image_as_synchronous_infer(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, tmp_path: Path
) -> None:
    cv2 = pytest.importorskip("cv2")
    accuracy, inference = load_script("accuracy"), load_script("inference")
    pyneat_runners(_by_centre_pixel(inference))
    # Mixed geometry, an image without people, a low score, and images past the queue depth of four.
    shapes = [(32, 48, 200), (40, 24, 0), (20, 30, 1), (64, 16, 90), (33, 47, 255)]
    records = _write_images(tmp_path / "val2017", cv2, *shapes)

    with inference.Yolo26mPose(_package(tmp_path)) as model:
        detections, _ = accuracy.predict(model, tmp_path / "val2017", records, 1)
        expected = []
        for record in records:
            image = accuracy.decode_image((tmp_path / "val2017" / record["file_name"]).read_bytes())
            expected += accuracy.coco_results(model.infer(image), record["id"], 1)

    assert detections == expected
    assert [row["image_id"] for row in detections] == [1, 3, 4, 5]
    assert min(row["score"] for row in detections) < inference.DISPLAY_SCORE


def test_lost_result_stops_accuracy(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, tmp_path: Path
) -> None:
    cv2 = pytest.importorskip("cv2")
    pyneat_runners(lambda letterboxed: [])
    accuracy, inference = load_script("accuracy"), load_script("inference")
    records = _write_images(tmp_path / "val2017", cv2, (16, 16, 1), (16, 16, 2))

    with inference.Yolo26mPose(_package(tmp_path)) as model, pytest.raises(RuntimeError):
        accuracy.predict(model, tmp_path / "val2017", records, 1)


def test_cli_prints_confident_people_in_image_pixels(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    inference = load_script("inference")
    outputs = _outputs(inference)
    # A second person scoring sigmoid(-2), about 0.12, is returned by infer() but not printed.
    outputs[3][0, 0, 0, 0] = -2.0
    # The 17 points start at the anchor centre and advance one 16-pixel cell each.
    outputs[7][0, 15, 20] = 0
    outputs[7][0, 15, 20, ::3] = np.arange(17)
    pyneat_runners(lambda letterboxed: outputs)
    image = np.zeros((640, 640, 3), np.uint8)
    assert cv2.imwrite(str(tmp_path / "people.png"), image)
    package = _package(tmp_path)
    arguments = ["--model-package-dir", str(package), "--input", str(tmp_path / "people.png")]

    assert inference.main(arguments) == 0

    (line,) = capsys.readouterr().out.splitlines()
    detection, points = line.split(" keypoints=")
    assert detection == "score=0.953 box=[312.0, 216.0, 376.0, 312.0]"
    assert points.split() == [f"{328 + 16 * index}.0,248.0,0.50" for index in range(17)]
