from __future__ import annotations

from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def _wider_face_truth() -> list:
    """Two WIDER FACE images: three faces the hard subset scores (one also easy), and one image without faces."""
    faces = np.array([[10, 10, 40, 40], [100, 100, 20, 20], [200, 50, 30, 30]], float)
    keep = {"easy": np.array([1]), "medium": np.array([1, 2]), "hard": np.array([1, 2, 3])}
    empty = {setting: np.zeros(0, int) for setting in ("easy", "medium", "hard")}
    return [("0--Parade", "a", faces, keep), ("0--Parade", "b", np.zeros((0, 4)), empty)]


def _heads(model: Any, faces: dict[tuple[int, int], tuple[float, list[float]]] | None = None) -> list[np.ndarray]:
    """The 12 channels-last head maps with a face of the given score and box offsets at each (stride, cell)."""
    maps = {
        (head, stride): np.zeros((1, model.INPUT_SIZE // stride, model.INPUT_SIZE // stride, channels), np.float32)
        for head, channels in model.HEADS.items()
        for stride in model.STRIDES
    }
    for (stride, cell), (score, box) in (faces or {}).items():
        grid = model.INPUT_SIZE // stride
        row, column = divmod(cell, grid)
        maps["cls", stride][0, row, column] = maps["obj", stride][0, row, column] = score
        maps["bbox", stride][0, row, column] = box
    return [maps[head, stride] for head in model.HEADS for stride in model.STRIDES]


class _Tensor:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def to_numpy(self, copy: bool) -> np.ndarray:
        return self.array.copy()


class _Enum:
    def __getattr__(self, member: str) -> str:
        return member


def _pyneat(heads_for: Callable[[np.ndarray], list[np.ndarray]]) -> SimpleNamespace:
    """PyNeat with a runner that answers each frame with heads_for(frame), synchronously or through push and pull."""

    class Runner:
        def __init__(self) -> None:
            self.pending: deque[np.ndarray] = deque()

        def run(self, tensors: list[np.ndarray], timeout_ms: int) -> list[_Tensor]:
            return [_Tensor(head) for head in heads_for(tensors[0])]

        def push(self, tensors: list[np.ndarray]) -> bool:
            self.pending.append(tensors[0])
            return True

        def pull(self, timeout_ms: int) -> SimpleNamespace:
            return SimpleNamespace(tensors=self.run([self.pending.popleft()], timeout_ms))

        def close_input(self) -> None:
            pass

        def close(self) -> None:
            pass

    class Model:
        def __init__(self, path: str, options: Any) -> None:
            self.options = options

        def build(self, tensors: list[np.ndarray], run_options: Any = None) -> Runner:
            return Runner()

    def options() -> SimpleNamespace:
        steps = {name: SimpleNamespace() for name in ("resize", "color_convert", "normalize")}
        return SimpleNamespace(preprocess=SimpleNamespace(**steps))

    return SimpleNamespace(
        Model=Model,
        ModelOptions=options,
        RunOptions=SimpleNamespace,
        Tensor=SimpleNamespace(from_numpy=lambda array, **options: array.copy()),
        **{name: _Enum() for name in ("AutoFlag", "InputKind", "PixelFormat", "PreprocessColorFormat", "ResizeMode")},
    )


def _write_image(path: Path, width: int, height: int) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((height, width, 3), 100, np.uint8))
    return path


def _package(tmp_path: Path) -> Path:
    package = tmp_path / "package"
    package.mkdir()
    (package / "yunet_s_w8a8_mpk.tar.gz").touch()
    return package


def test_decode_places_a_cell_as_facedetectoryn_does(load_script: Callable[[str], ModuleType]) -> None:
    model = load_script("inference").YunetS
    # Stride 16, row 3, column 5.
    heads = _heads(model, {(16, 3 * 40 + 5): (0.0, [0.5, 0.25, np.log(2.0), np.log(3.0)])})
    heads[1][0, 3, 5], heads[4][0, 3, 5] = 0.81, 0.64
    heads[10][0, 3, 5] = [0.5, 0.5, 1, 1, 2, 2, 3, 3, -1, -1]

    faces = model.decode(heads)

    # Centre (5.5, 3.25) cells, size 2 x 3 cells, at 16 pixels per cell.
    np.testing.assert_allclose(faces.boxes, [[5.5 * 16 - 16, 3.25 * 16 - 24, 32, 48]], rtol=1e-6)
    np.testing.assert_allclose(faces.scores, [np.sqrt(0.81 * 0.64)], rtol=1e-6)
    np.testing.assert_allclose(faces.landmarks, [[[88, 56], [96, 64], [112, 80], [128, 96], [64, 32]]])


def test_decode_keeps_the_best_of_overlapping_faces_and_drops_low_scores(
    load_script: Callable[[str], ModuleType],
) -> None:
    model = load_script("inference").YunetS
    box = [0.0, 0.0, np.log(4.0), np.log(4.0)]
    # Two neighbouring cells find the same 32-pixel face, and a third, far away, scores under the threshold.
    heads = _heads(model, {(8, 20 * 80 + 40): (0.6, box), (8, 20 * 80 + 41): (0.9, box), (8, 0): (0.2, box)})

    faces = model.decode(heads)

    np.testing.assert_allclose(faces.scores, [0.9])
    np.testing.assert_allclose(faces.boxes, [[41 * 8 - 16, 20 * 8 - 16, 32, 32]])


def test_decode_rejects_a_head_map_of_the_wrong_size_or_with_non_finite_values(
    load_script: Callable[[str], ModuleType],
) -> None:
    model = load_script("inference").YunetS
    heads = _heads(model)

    assert len(model.decode(heads).scores) == 0
    with pytest.raises(RuntimeError, match="unexpected kps_32 shape"):
        model.decode([*heads[:-1], heads[-1][..., :8]])
    heads[0][0, 0, 0] = np.nan
    with pytest.raises(RuntimeError, match="cls_8 contains non-finite values"):
        model.decode(heads)


def test_customer_command_prints_each_face_in_image_pixels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    load_script: Callable[[str], ModuleType],
) -> None:
    inference = load_script("inference")
    image = _write_image(tmp_path / "faces.jpg", 1024, 768)
    heads = _heads(inference.YunetS, {(8, 20 * 80 + 40): (0.9, [0.0, 0.0, np.log(4.0), np.log(4.0)])})
    monkeypatch.setattr(inference, "pyneat", _pyneat(lambda frame: heads))

    inference.main(["--model-package-dir", str(_package(tmp_path)), "--input", str(image)])

    # Neat fits the 1024x768 image at gain 0.625 with 80 rows of padding above it.
    assert capsys.readouterr().out.splitlines() == [
        "score=0.900 box=[486.4, 102.4, 51.2, 51.2] landmarks=[[512.0, 128.0], [512.0, 128.0], [512.0, 128.0], "
        "[512.0, 128.0], [512.0, 128.0]]",
        "1 face(s)",
    ]


# Neat rounds the shorter side up: 297x401 fits at 474.01 pixels wide, so 475, with 82 columns of padding on the left
# where rounding to nearest would leave 83, and the image scales by 475/297 across and 640/401 down.
@pytest.mark.parametrize(
    ("width", "height", "left", "top", "gain"),
    [(1024, 768, 0, 80, (640 / 1024, 640 / 1024)), (297, 401, 82, 0, (475 / 297, 640 / 401))],
)
def test_faces_return_to_frame_pixels_through_neats_letterbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
    width: int,
    height: int,
    left: int,
    top: int,
    gain: tuple[float, float],
) -> None:
    inference = load_script("inference")
    heads = _heads(inference.YunetS, {(8, 20 * 80 + 40): (0.9, [0.0, 0.0, np.log(4.0), np.log(4.0)])})
    monkeypatch.setattr(inference, "pyneat", _pyneat(lambda frame: heads))
    model = inference.YunetS(_package(tmp_path))
    gain_x, gain_y = gain

    faces = model.faces([_Tensor(head) for head in heads], width, height)

    np.testing.assert_allclose(faces.boxes, [[(304 - left) / gain_x, (144 - top) / gain_y, 32 / gain_x, 32 / gain_y]])
    np.testing.assert_allclose(faces.landmarks, [[[(320 - left) / gain_x, (160 - top) / gain_y]] * 5])


# Neat fits 1024x1365 at 481x640, 480.12 rounded up, with 79 columns of padding on the left. A face covering exactly
# the resized image covers the whole frame; one gain of 640/1365 for both axes would make it 1025.9 pixels wide.
@pytest.mark.parametrize(
    ("width", "height", "box"),
    [(1024, 1365, [79, 0, 481, 640]), (1365, 1024, [0, 79, 640, 481])],
)
def test_a_face_covering_neats_resized_image_returns_to_the_whole_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_script: Callable[[str], ModuleType],
    width: int,
    height: int,
    box: list[int],
) -> None:
    inference = load_script("inference")
    left, top, box_width, box_height = box
    # At stride 32, the face's centre falls in one cell, with the remainder as the offset within it.
    column, row = divmod(left + box_width / 2, 32), divmod(top + box_height / 2, 32)
    offsets = [column[1] / 32, row[1] / 32, np.log(box_width / 32), np.log(box_height / 32)]
    heads = _heads(inference.YunetS, {(32, int(row[0]) * 20 + int(column[0])): (0.9, offsets)})
    monkeypatch.setattr(inference, "pyneat", _pyneat(lambda frame: heads))
    model = inference.YunetS(_package(tmp_path))

    faces = model.faces([_Tensor(head) for head in heads], width, height)

    np.testing.assert_allclose(faces.boxes, [[0, 0, width, height]], atol=1e-3)


def test_a_frame_over_neats_source_limit_shrinks_first_and_faces_return_to_frame_pixels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    inference = load_script("inference")
    heads = _heads(inference.YunetS, {(8, 20 * 80 + 40): (0.9, [0.0, 0.0, np.log(4.0), np.log(4.0)])})
    received = []
    monkeypatch.setattr(inference, "pyneat", _pyneat(lambda frame: received.append(frame.shape) or heads))
    model = inference.YunetS(_package(tmp_path), max_frame_width=4096, max_frame_height=4096)

    # A 1024x5541 WIDER FACE image halves to 512x2770, which Neat fits at 119x640 with 260 columns of padding on the
    # left; the faces then scale back by 1024/512 across and 5541/2770 down.
    faces = model.infer(np.zeros((5541, 1024, 3), np.uint8))

    assert received == [(2770, 512, 3)]
    (gain_x, gain_y), (scale_x, scale_y) = (119 / 512, 640 / 2770), (1024 / 512, 5541 / 2770)
    np.testing.assert_allclose(
        faces.boxes,
        [[(304 - 260) / gain_x * scale_x, 144 / gain_y * scale_y, 32 / gain_x * scale_x, 32 / gain_y * scale_y]],
    )
    np.testing.assert_allclose(faces.landmarks, [[[(320 - 260) / gain_x * scale_x, 160 / gain_y * scale_y]] * 5])


def test_queued_predictions_match_synchronous_infer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    accuracy, inference = load_script("accuracy"), load_script("inference")
    root = tmp_path / "wider-face-val"
    # Six images, more than the queue holds, each with a face whose place depends on the image's width.
    items = [("0--Parade", f"image_{index}") for index in range(6)]
    widths = [320 + 64 * index for index in range(6)]
    for (event, name), width in zip(items, widths, strict=True):
        _write_image(root / accuracy.IMAGES / event / f"{name}.jpg", width, 480)

    def heads_for(frame: np.ndarray) -> list[np.ndarray]:
        cell = 20 * 80 + frame.shape[1] // 16
        return _heads(inference.YunetS, {(8, cell): (0.9, [0.0, 0.0, np.log(4.0), np.log(4.0)])})

    monkeypatch.setattr(inference, "pyneat", _pyneat(heads_for))
    monkeypatch.setattr(accuracy, "pyneat", inference.pyneat)
    model = inference.YunetS(_package(tmp_path), max_frame_width=4096, max_frame_height=4096)

    queued, _ = accuracy.predict(model, root, items)

    assert list(queued) == items
    for item, rows in queued.items():
        expected = accuracy.widerface_rows(model.infer(accuracy.read_rgb(root, *item)))
        np.testing.assert_array_equal(rows, expected)
    assert len({float(rows[0, 0]) for rows in queued.values()}) == len(items)


def test_dataset_is_the_extracted_folder_or_the_directory_holding_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    accuracy = load_script("accuracy")
    root = tmp_path / "wider-face-val"
    for required in (accuracy.IMAGES, accuracy.GROUND_TRUTH):
        (root / required).mkdir(parents=True)
    monkeypatch.setattr(accuracy, "load_ground_truth", lambda directory: _wider_face_truth())

    for directory in (tmp_path, root):
        found, ground_truth, available = accuracy.load_dataset(directory, None)
        assert (found, [entry[:2] for entry in ground_truth], available) == (
            root,
            [("0--Parade", "a"), ("0--Parade", "b")],
            2,
        )
    _, sampled, available = accuracy.load_dataset(root, 1)
    assert (len(sampled), available) == (1, 2)
    with pytest.raises(SystemExit, match="has no WIDER_val/images/"):
        accuracy.load_dataset(tmp_path / "missing", None)


def test_wider_face_ap_rewards_found_faces_and_ignores_unscored_ones(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    truth = _wider_face_truth()
    perfect = {("0--Parade", "a"): np.array([[10, 10, 40, 40, 0.9], [100, 100, 20, 20, 0.8], [200, 50, 30, 30, 0.7]])}
    missing = {("0--Parade", "a"): np.array([[10, 10, 40, 40, 0.9], [100, 100, 20, 20, 0.8]])}

    assert accuracy.evaluate(perfect, truth) == pytest.approx(
        {"widerface_ap_easy": 1.0, "widerface_ap_medium": 1.0, "widerface_ap_hard": 1.0}
    )
    found = accuracy.evaluate(missing, truth)
    # The missed third face caps the hard subset's recall at 2 of 3; the other subsets never score it.
    assert (found["widerface_ap_easy"], found["widerface_ap_medium"]) == pytest.approx((1.0, 1.0))
    assert found["widerface_ap_hard"] == pytest.approx(2 / 3)


def test_wider_face_ap_scores_detections_when_every_score_is_equal(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    truth = _wider_face_truth()
    single = {("0--Parade", "a"): np.array([[10, 10, 40, 40, 0.9]])}

    # A lone detection must score, not fall to AP 0; with no detections only placeholders remain and AP is 0.
    assert accuracy.evaluate(single, truth[:1]) == pytest.approx(
        {"widerface_ap_easy": 1.0, "widerface_ap_medium": 0.5, "widerface_ap_hard": 1 / 3}
    )
    assert accuracy.evaluate({}, truth) == pytest.approx(
        {"widerface_ap_easy": 0.0, "widerface_ap_medium": 0.0, "widerface_ap_hard": 0.0}
    )


def test_wider_face_ap_rejects_images_without_a_scored_face(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")

    with pytest.raises(ValueError, match="no easy faces"):
        accuracy.evaluate({}, _wider_face_truth()[1:])


def test_baseline_feeds_the_converted_graph_the_host_letterbox_and_maps_faces_back(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    baseline, calibration = load_script("baseline_accuracy"), load_script("calibration")
    model = load_script("inference").YunetS
    root = tmp_path / "wider-face-val"
    _write_image(root / baseline.accuracy.IMAGES / "0--Parade" / "a.jpg", 1024, 768)
    received = []
    heads = _heads(model, {(8, 20 * 80 + 40): (0.9, [0.0, 0.0, np.log(4.0), np.log(4.0)])})

    class Session:
        def run(self, outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            received.append(feeds[baseline.INPUT])
            # The converted graph returns NCHW maps.
            return [head.transpose(0, 3, 1, 2) for head in heads]

    ((item, rows),) = baseline.predict(Session(), root, [("0--Parade", "a")])

    image = calibration.letterbox(np.full((768, 1024, 3), 100, np.uint8)).astype(np.float32)
    np.testing.assert_array_equal(received[0], image.transpose(2, 0, 1)[None])
    assert item == ("0--Parade", "a")
    np.testing.assert_allclose(rows, [[486.4, 102.4, 51.2, 51.2, 0.9]], rtol=1e-6)


def test_baseline_scores_with_the_accuracy_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    baseline = load_script("baseline_accuracy")
    truth = _wider_face_truth()
    rows = [np.array([[10, 10, 40, 40, 0.9], [100, 100, 20, 20, 0.8]]), np.zeros((0, 5))]
    saved = []
    monkeypatch.setattr(baseline.accuracy, "load_dataset", lambda directory, limit: (directory, truth, 2))
    monkeypatch.setattr(baseline.onnx_baseline, "open_session", lambda graph: "session")
    monkeypatch.setattr(
        baseline, "predict", lambda session, root, items: (pair for pair in zip(items, rows, strict=True))
    )
    monkeypatch.setattr(baseline.onnx_baseline, "save", lambda *arguments: saved.append(arguments))
    arguments = ["--model-dir", str(tmp_path), "--dataset", f"wider-face-val={tmp_path}", "--output", str(tmp_path)]

    assert baseline.main(arguments) == 0

    ((_, graphs, names, available, metrics, conditions),) = saved
    assert (graphs, names, available) == ({tmp_path / "model.onnx": "session"}, ["0--Parade/a", "0--Parade/b"], 2)
    assert metrics == pytest.approx({"widerface_ap_easy": 1.0, "widerface_ap_medium": 1.0, "widerface_ap_hard": 2 / 3})
    assert conditions == baseline.CONDITIONS


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    scored = accuracy["datasets"]["wider-face-val"]
    assert (scored["evaluated_samples"], scored["available_samples"]) == (3226, 3226)
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
