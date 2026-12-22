from __future__ import annotations

import hashlib
import json
import sys
import types
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

# MediaPipe's PoseLandmark order (mediapipe/python/solutions/pose.py) and COCO's keypoint order.
MEDIAPIPE_LANDMARKS = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]
COCO_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


def _outputs(records: np.ndarray | None = None, logit: float = 0.0) -> list[np.ndarray]:
    """The model's three outputs as the board returns them: landmark records, pose logit and world landmarks."""
    landmarks = np.zeros((39, 5), np.float32) if records is None else records
    return [landmarks.reshape(1, 195), np.full((1, 1), logit, np.float32), np.zeros((1, 117), np.float32)]


def test_coco_keypoints_are_the_same_named_mediapipe_landmarks(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")

    assert accuracy.COCO_LANDMARKS == [MEDIAPIPE_LANDMARKS.index(name) for name in COCO_KEYPOINTS]


def test_keypoints_map_the_coco_landmarks_from_the_crop_to_the_image(load_script: Callable[[str], ModuleType]) -> None:
    accuracy, model = load_script("accuracy"), load_script("inference").BlazeposeGhumHeavy
    records = np.zeros((39, 5), np.float32)
    # Landmark i sits at (i, 2i) in the 256 px input with visibility logit 2; records 33-38 are auxiliary.
    records[:, 0] = np.arange(39)
    records[:, 1] = 2 * np.arange(39)
    records[:, 3] = 2.0
    records[33:, :2] = 1000.0
    pose = model.pose(_outputs(records, logit=np.log(4.0)), 256, 256)

    person = accuracy.detection(7, 1, pose, 70.0, 40.0, 512.0)

    # The 512 px square starts at (70, 40), so an input pixel is 2 image pixels: the nose (landmark 0) is at
    # (70, 40) and the right ankle (landmark 28) at (70 + 2 * 28, 40 + 4 * 28).
    points = np.reshape(person["keypoints"], (17, 3))
    np.testing.assert_allclose(points[0], [70, 40, 1 / (1 + np.exp(-2.0))], rtol=1e-6)
    np.testing.assert_allclose(points[16, :2], [126, 152])
    landmarks = np.array(accuracy.COCO_LANDMARKS)
    np.testing.assert_allclose(points[:, :2], np.column_stack([70 + 2 * landmarks, 40 + 4 * landmarks]))
    assert (person["image_id"], person["category_id"], person["score"]) == (7, 1, pytest.approx(0.8))


def test_pose_scales_the_landmarks_to_the_image_and_keeps_the_33_body_landmarks(
    load_script: Callable[[str], ModuleType],
) -> None:
    model = load_script("inference").BlazeposeGhumHeavy
    records = np.zeros((39, 5), np.float32)
    records[:, :3] = [64.0, 128.0, -32.0]
    records[:, 4] = -3.0
    world = np.tile(np.float32([0.1, -0.2, 0.3]), (39, 1))
    outputs = [records.reshape(1, 195), np.zeros((1, 1), np.float32), world.reshape(1, 117)]

    # A 512x128 image stretched to 256x256: x and z scale by 2 and y by 0.5.
    pose = model.pose(outputs, 512, 128)

    assert pose.landmarks.shape == (33, 3) and pose.world_landmarks.shape == (33, 3)
    np.testing.assert_allclose(pose.landmarks, [[128, 64, -64]] * 33)
    np.testing.assert_allclose(pose.presence, 1 / (1 + np.exp(3.0)))
    np.testing.assert_allclose(pose.world_landmarks, [[0.1, -0.2, 0.3]] * 33, rtol=1e-6)


def test_pose_scores_keep_the_order_of_logits_that_tie_in_bf16(load_script: Callable[[str], ModuleType]) -> None:
    model = load_script("inference").BlazeposeGhumHeavy

    scores = [model.pose(_outputs(logit=x), 256, 256).score for x in (-6, 0, 6, 8)]

    assert 0 < scores[0] < scores[1] == 0.5 < scores[2] < scores[3] < 1
    np.testing.assert_allclose(scores, 1 / (1 + np.exp(-np.array([-6, 0, 6, 8], np.float64))), rtol=1e-6)


def test_pose_reads_the_outputs_in_order_in_any_layout(load_script: Callable[[str], ModuleType]) -> None:
    model = load_script("inference").BlazeposeGhumHeavy
    records = np.arange(195, dtype=np.float32).reshape(39, 5) / 10
    flat = _outputs(records, logit=np.log(7 / 3))

    expected = model.pose(flat, 300, 300)
    pose = model.pose([output.reshape(1, 1, 1, -1) for output in flat], 300, 300)

    np.testing.assert_array_equal(pose.landmarks, expected.landmarks)
    np.testing.assert_array_equal(pose.visibility, expected.visibility)
    assert pose.score == pytest.approx(0.7) == expected.score


@pytest.mark.parametrize(("output", "value"), [(0, np.nan), (0, np.inf), (1, np.nan), (2, -np.inf)])
def test_pose_rejects_non_finite_outputs(output: int, value: float, load_script: Callable[[str], ModuleType]) -> None:
    model = load_script("inference").BlazeposeGhumHeavy
    outputs = _outputs()
    outputs[output].reshape(-1)[0] = value

    with pytest.raises(RuntimeError, match="non-finite"):
        model.pose(outputs, 256, 256)


@pytest.mark.parametrize("order", [[2, 1, 0], [0, 1], [1, 0, 2]])
def test_pose_rejects_other_outputs(order: list[int], load_script: Callable[[str], ModuleType]) -> None:
    model = load_script("inference").BlazeposeGhumHeavy
    outputs = _outputs()

    with pytest.raises(RuntimeError, match="unexpected model outputs"):
        model.pose([outputs[index] for index in order], 256, 256)


def test_scored_people_are_non_crowd_with_labelled_keypoints(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    annotations = [
        {"id": 1, "image_id": 5, "num_keypoints": 3, "iscrowd": 0},
        {"id": 2, "image_id": 5, "num_keypoints": 0, "iscrowd": 0},
        {"id": 3, "image_id": 5, "num_keypoints": 0, "iscrowd": 1},
        {"id": 4, "image_id": 2, "num_keypoints": 17, "iscrowd": 0},
        {"id": 5, "image_id": 9, "num_keypoints": 4, "iscrowd": 0},
    ]

    scored = accuracy.people(annotations, [2, 5])

    assert {image: [person["id"] for person in persons] for image, persons in scored.items()} == {2: [4], 5: [1]}


def test_scored_images_are_those_with_labelled_keypoints_and_must_number_2346(
    monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    accuracy = load_script("accuracy")
    ground_truth = types.SimpleNamespace(
        dataset={
            "annotations": [
                {"image_id": 5, "num_keypoints": 3},
                {"image_id": 5, "num_keypoints": 0},
                {"image_id": 2, "num_keypoints": 17},
                {"image_id": 9, "num_keypoints": 0},
            ]
        }
    )
    monkeypatch.setattr(accuracy, "SCORED_IMAGES", 2)

    assert accuracy.scored_image_ids(ground_truth) == [2, 5]
    monkeypatch.setattr(accuracy, "SCORED_IMAGES", 2346)
    with pytest.raises(SystemExit, match="expected 2346 images"):
        accuracy.scored_image_ids(ground_truth)


# A 640x480 gray image (51) with a 60x120 person at (100, 80), a 40x40 one at (600, 440) whose square runs past the
# image's edges, a crowd and an unlabelled person; a second image without people is not scored.
PEOPLE = [
    {"id": 11, "image_id": 1, "iscrowd": 0, "num_keypoints": 2, "bbox": [100.0, 80.0, 60.0, 120.0]},
    {"id": 12, "image_id": 1, "iscrowd": 0, "num_keypoints": 1, "bbox": [600.0, 440.0, 40.0, 40.0]},
    {"id": 13, "image_id": 1, "iscrowd": 1, "num_keypoints": 0, "bbox": [0.0, 0.0, 50.0, 50.0]},
    {"id": 14, "image_id": 1, "iscrowd": 0, "num_keypoints": 0, "bbox": [300.0, 0.0, 20.0, 50.0]},
]


def _coco(directory: Path) -> types.SimpleNamespace:
    # Skipped where OpenCV is missing, as in the DevKit's test environment; the stage test below needs none.
    cv2 = pytest.importorskip("cv2")

    (directory / "val2017").mkdir(parents=True)
    cv2.imwrite(str(directory / "val2017/000000000001.png"), np.full((480, 640, 3), 51, np.uint8))
    return types.SimpleNamespace(
        dataset={
            "images": [{"id": 1, "file_name": "000000000001.png"}, {"id": 2, "file_name": "000000000002.jpg"}],
            "annotations": PEOPLE,
            "categories": [{"id": 1, "name": "person"}],
        }
    )


def _model(crops: list[np.ndarray]) -> Callable[[np.ndarray], list[np.ndarray]]:
    """A model that records each crop and returns every landmark at the crop center, visibility logit 0."""
    logits = iter([np.log(3.0), 0.0])

    def infer(pixels: np.ndarray) -> list[np.ndarray]:
        crops.append(pixels)
        records = np.zeros((39, 5), np.float32)
        records[:, :2] = 128.0
        return _outputs(records, logit=next(logits))

    return infer


def _scored(monkeypatch: pytest.MonkeyPatch, accuracy: ModuleType, ground_truth: types.SimpleNamespace) -> list:
    """Replace COCO scoring, which the board's faster-coco-eval does, and record what it receives."""
    calls: list = []

    def evaluate(truth: Any, detections: list[dict], image_ids: list[int]) -> dict[str, float]:
        calls.append((truth, detections, image_ids))
        return dict.fromkeys(accuracy.METRICS, 0.5)

    monkeypatch.setattr(accuracy, "COCO", lambda path: ground_truth)
    monkeypatch.setattr(accuracy, "SCORED_IMAGES", 1)
    monkeypatch.setattr(accuracy, "evaluate", evaluate)
    return calls


def _assert_people_cropped_and_mapped_back(crops: list[np.ndarray], calls: list) -> None:
    # Only the two labelled non-crowd people run, each as a 256x256 crop of the gray image; past the image's edges,
    # the second person's 50 px square repeats the gray.
    assert [(pixels.shape, pixels.dtype) for pixels in crops] == [((256, 256, 3), np.float32)] * 2
    for pixels in crops:
        np.testing.assert_allclose(pixels, 51 / 255, atol=1e-6)
    ((_, detections, image_ids),) = calls
    assert image_ids == [1]
    # A landmark at the crop center maps to the box center: (130, 140) and (620, 460).
    assert [(person["image_id"], person["category_id"], person["score"]) for person in detections] == [
        (1, 1, pytest.approx(0.75, abs=1e-7)),
        (1, 1, 0.5),
    ]
    for person, center in zip(detections, [(130, 140), (620, 460)]):
        np.testing.assert_allclose(np.reshape(person["keypoints"], (17, 3)), [[*center, 0.5]] * 17)


def test_accuracy_crops_each_person_for_the_mpk_and_reports_the_scored_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    build_mpk: Path,
) -> None:
    accuracy = load_script("accuracy")
    calls = _scored(monkeypatch, accuracy, _coco(tmp_path / "coco"))
    crops: list[np.ndarray] = []
    infer = _model(crops)
    # Neat takes each 256x256 uint8 crop as an image and scales its pixels to [0, 1].
    runners = pyneat_runners(lambda pixels: infer(pixels.astype(np.float32) / np.float32(255)))

    accuracy.main(
        [
            "--mpk",
            f"model={build_mpk}",
            "--dataset",
            f"coco-2017-val={tmp_path / 'coco'}",
            "--output",
            str(tmp_path / "output"),
        ]
    )

    pyneat = sys.modules["pyneat"]
    ((path, options),) = [call.args for call in pyneat.Model.call_args_list]
    preprocess = options.preprocess
    assert Path(path).name == build_mpk.name
    assert (preprocess.kind, preprocess.input_max_width, preprocess.input_max_height) == (
        pyneat.InputKind.Image,
        256,
        256,
    )
    assert (preprocess.resize.mode, preprocess.normalize.has_explicit_stats) == (pyneat.ResizeMode.Stretch, True)
    assert [[(pixels.shape, pixels.dtype)] for (pixels,) in runners[0].inputs] == [[((256, 256, 3), np.uint8)]] * 2
    _assert_people_cropped_and_mapped_back(crops, calls)
    report = json.loads((tmp_path / "output/model-report.json").read_text(encoding="utf-8"))
    result = report["datasets"]["coco-2017-val"]
    assert (result["split"], result["evaluated_samples"], result["available_samples"]) == ("val2017", 1, 1)
    assert result["details"]["people"] == 2
    assert result["details"]["distinct_pose_scores"] == 2
    assert result["details"]["pose_scores_at_one"] == 0
    assert result["metrics"] == dict.fromkeys(accuracy.METRICS, 0.5)


def _landmarks(pixels: np.ndarray) -> list[np.ndarray]:
    """Outputs seeded by every input byte, so a wrong or reordered input changes the prediction."""
    seed = int.from_bytes(hashlib.sha256(pixels.tobytes()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return [
        rng.uniform(0, 256, (1, 195)).astype(np.float32),
        rng.normal(0, 4, (1, 1)).astype(np.float32),
        rng.normal(0, 1, (1, 117)).astype(np.float32),
    ]


def test_queued_accuracy_scores_each_person_as_synchronous_infer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    build_mpk: Path,
) -> None:
    cv2 = pytest.importorskip("cv2")
    accuracy, inference = load_script("accuracy"), load_script("inference")
    # Six people on a noise image, more than the queue holds, each crop different from the others.
    image = np.random.default_rng(1).integers(0, 256, (480, 640, 3), np.uint8)
    (tmp_path / "coco/val2017").mkdir(parents=True)
    assert cv2.imwrite(str(tmp_path / "coco/val2017/000000000001.png"), image[..., ::-1])
    persons = [
        {"id": 20 + index, "image_id": 1, "iscrowd": 0, "num_keypoints": 3, "bbox": [90.0 * index, 50.0, 80.0, 160.0]}
        for index in range(6)
    ]
    ground_truth = types.SimpleNamespace(
        dataset={
            "images": [{"id": 1, "file_name": "000000000001.png"}],
            "annotations": persons,
            "categories": [{"id": 1, "name": "person"}],
        }
    )
    calls = _scored(monkeypatch, accuracy, ground_truth)
    pyneat_runners(_landmarks)
    squares = accuracy.read_crops(tmp_path / "coco/val2017/000000000001.png", persons)
    assert len({pixels.tobytes() for *_, pixels in squares}) == 6
    with inference.BlazeposeGhumHeavy(build_mpk.parent) as model:
        expected = [
            accuracy.detection(1, 1, model.infer(pixels), left, top, side) for left, top, side, pixels in squares
        ]

    accuracy.main(
        [
            "--mpk",
            f"model={build_mpk}",
            "--dataset",
            f"coco-2017-val={tmp_path / 'coco'}",
            "--output",
            str(tmp_path / "output"),
        ]
    )

    ((_, detections, _),) = calls
    assert detections == expected
    assert len({person["score"] for person in detections}) == 6


def test_infer_rejects_an_image_neat_cannot_take(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, build_mpk: Path
) -> None:
    pyneat_runners(_landmarks)
    model = load_script("inference").BlazeposeGhumHeavy(build_mpk.parent, max_image_width=300, max_image_height=200)

    with pytest.raises(ValueError, match="HWC uint8 RGB"):
        model.infer(np.zeros((100, 100, 3), np.float32))
    with pytest.raises(ValueError, match="exceeds the configured 300x200"):
        model.infer(np.zeros((201, 100, 3), np.uint8))


def test_an_image_limit_beyond_neats_source_size_is_rejected(
    load_script: Callable[[str], ModuleType], build_mpk: Path
) -> None:
    model = load_script("inference").BlazeposeGhumHeavy

    with pytest.raises(ValueError, match="max_image_height must be from 1 to 4096, got 4097"):
        model(build_mpk.parent, max_image_width=4096, max_image_height=4097)


def test_inference_cli_prints_the_landmarks_of_the_image(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    build_mpk: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    runners = pyneat_runners(_landmarks)
    image = np.random.default_rng(0).integers(0, 256, (300, 200, 3), np.uint8)
    path = tmp_path / "person.png"
    assert cv2.imwrite(str(path), image[..., ::-1])
    inference = load_script("inference")

    assert inference.main(["--model-package-dir", str(build_mpk.parent), "--input", str(path)]) == 0

    ((pixels,),) = runners[0].inputs
    np.testing.assert_array_equal(pixels, image)
    pose = inference.BlazeposeGhumHeavy.pose(_landmarks(image), 200, 300)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"pose score={pose.score:.3f}"
    assert len(lines) == 34
    x, y, z = pose.landmarks[32]
    assert lines[33] == f"landmark=32 x={x:.1f} y={y:.1f} z={z:.1f} visibility={pose.visibility[32]:.3f}"


def test_baseline_scores_the_onnx_as_accuracy_scores_the_mpk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline = load_script("baseline_accuracy")
    accuracy = baseline.accuracy
    calls = _scored(monkeypatch, accuracy, _coco(tmp_path / "coco"))
    crops: list[np.ndarray] = []
    infer = _model(crops)
    requests: list[tuple[list[str], tuple[int, ...]]] = []

    class Session:
        def run(self, names: list[str], inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            (pixels,) = inputs.values()
            requests.append((names, pixels.shape))
            return infer(pixels[0])

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    graph = tmp_path / "onnx/model.onnx"
    graph.parent.mkdir()
    graph.write_bytes(b"graph")
    monkeypatch.setattr(baseline.onnx_baseline, "open_session", lambda path: Session() if path == graph else None)
    output = tmp_path / "baseline"

    baseline.main(
        [
            "--model-dir",
            str(graph.parent),
            "--dataset",
            f"coco-2017-val={tmp_path / 'coco'}",
            "--output",
            str(output),
        ]
    )

    # The ONNX takes the crop channels-last, as the MPK does, with a batch axis, input_1 [1, 256, 256, 3], and
    # returns the three outputs the package keeps, in its order.
    assert requests == [(["Identity", "pose_presence_logit", "Identity_4"], (1, 256, 256, 3))] * 2
    _assert_people_cropped_and_mapped_back(crops, calls)
    result = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    assert (result["evaluated_samples"], result["available_samples"]) == (1, 1)
    (reference,) = result["reference_metrics"]
    assert (reference["origin"], reference["script"]) == ("baseline", "scripts/baseline_accuracy.py")
    assert reference["metrics"] == dict.fromkeys(accuracy.METRICS, 0.5)


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    # The val2017 images that hold a person with labelled keypoints.
    assert accuracy["datasets"]["coco-2017-val"]["evaluated_samples"] == 2346
