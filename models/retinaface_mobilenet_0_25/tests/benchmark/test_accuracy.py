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
    assert accuracy["datasets"]["wider-face-val"]["evaluated_samples"] == 3226


# Host checks for what the DevKit run cannot show: the benchmark's matching rules, the decoder's units and limits,
# the queued loop matching infer(), a lost result, and the standalone command on one image.

IMAGE_SIZE = 640
# Cells of each level, coarsest first, as the package orders its heads.
LEVEL_CELLS = (20, 40, 80)
# Test faces sit on the finest level's first anchor, a 16-pixel square on the center of an 8-pixel cell.
STRIDE, ANCHOR = 8, 16
# The row of each test face. Its column is COLUMN_OFFSET cells further, so a decoder that swaps rows and columns
# puts every face in the wrong place.
FACE_CELLS = (30, 40, 50)
COLUMN_OFFSET = 5


def face_center(cell: int) -> float:
    return (cell + 0.5) * STRIDE


def heads_for(frame: np.ndarray) -> list[np.ndarray]:
    """The nine heads as the package returns them, with as many faces as a fortieth of the frame's green value.

    Face k sits in row FACE_CELLS[k], COLUMN_OFFSET columns right of the diagonal, with zero offsets, so its box is
    that cell's first anchor and its five landmarks are the anchor's center. Its score rises with k.
    """
    count = round(int(frame[0, 0, 1]) / 40)
    landmarks, boxes, logits = (
        [np.zeros((1, cells, cells, 2 * values), np.float32) for cells in LEVEL_CELLS] for values in (10, 4, 2)
    )
    for level in logits:
        level[..., 1::2] = -10  # No face on any anchor.
    for index, cell in enumerate(FACE_CELLS[:count]):
        logits[-1][0, cell, cell + COLUMN_OFFSET, 1] = 2 + index

    # The compiler returns an ONNX (1, rows, columns, values) head as (1, columns, values, rows).
    return [head.transpose(0, 2, 3, 1).copy() for head in (*landmarks, *boxes, *logits)]


def face_row(
    cell: int, index: int, gain: tuple[float, float] = (1.0, 1.0), left: float = 0.0, top: float = 0.0
) -> list[float]:
    """infer()'s row for heads_for()'s face number index, on a frame whose width and height the letterbox scaled by
    gain and padded left and top."""
    gain_x, gain_y = gain
    x, y = (face_center(cell + COLUMN_OFFSET) - left) / gain_x, (face_center(cell) - top) / gain_y
    half_x, half_y = ANCHOR / 2 / gain_x, ANCHOR / 2 / gain_y
    score = 1 / (1 + np.exp(-(2 + index)))

    return [x - half_x, y - half_y, x + half_x, y + half_y, score, *[x, y] * 5]


def truth_box(cell: int, top: float = 0.0) -> list[float]:
    """The ground-truth [x, y, width, height] box that heads_for()'s face covers exactly at gain 1."""
    return [face_center(cell + COLUMN_OFFSET) - ANCHOR / 2, face_center(cell) - top - ANCHOR / 2, ANCHOR, ANCHOR]


def assert_retinaface_options(pyneat: MagicMock, max_side: int) -> None:
    """The class's Neat settings: BGR pixels from 0 to 255 minus the mean, letterboxed, and no Neat box decoder."""
    options = pyneat.ModelOptions.return_value
    preprocess = options.preprocess
    assert (preprocess.input_max_width, preprocess.input_max_height) == (max_side, max_side)
    assert preprocess.resize.mode == pyneat.ResizeMode.Letterbox
    assert (preprocess.color_convert.input_format, preprocess.color_convert.output_format) == (
        pyneat.PreprocessColorFormat.RGB,
        pyneat.PreprocessColorFormat.BGR,
    )
    # Neat reads the mean in RGB order.
    assert preprocess.normalize.mean == [123 / 255, 117 / 255, 104 / 255]
    assert preprocess.normalize.stddev == [1.0 / 255] * 3
    assert preprocess.normalize.has_explicit_stats is True


@pytest.fixture
def write_wider(tmp_path: Path) -> Callable[..., list[str]]:
    """Write one event of JPEGs and the benchmark's three ground-truth files. Return the image names.

    Each image is (height, width, faces heads_for() finds, [x, y, width, height] boxes, and the box rows that count
    as easy, medium and hard, numbered from 0).
    """
    cv2 = pytest.importorskip("cv2")
    scipy_io = pytest.importorskip("scipy.io")
    event = "0--Parade"

    def cells(values: list[Any]) -> np.ndarray:
        column = np.empty((len(values), 1), dtype=object)
        column[:, 0] = values
        return column

    def write(*images: tuple[int, int, int, list[list[float]], tuple[list[int], list[int], list[int]]]) -> list[str]:
        image_dir = tmp_path / "WIDER_val" / "images" / event
        image_dir.mkdir(parents=True)
        truth_dir = tmp_path / "eval_tools" / "ground_truth"
        truth_dir.mkdir(parents=True)

        files = [f"0_Parade_{index}" for index in range(len(images))]
        for file, (height, width, count, _, _) in zip(files, images):
            # A flat color survives JPEG: red marks the RGB order, green carries the face count.
            rgb = np.full((height, width, 3), [200, 40 * count, 0], np.uint8)
            assert cv2.imwrite(str(image_dir / f"{file}.jpg"), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 100])

        boxes = cells([np.array(image[3], np.float64).reshape(-1, 4) for image in images])
        for level, difficulty in enumerate(("easy", "medium", "hard")):
            # The benchmark numbers an image's faces from 1.
            counted = cells([np.array(image[4][level], np.float64).reshape(-1, 1) + 1 for image in images])
            scipy_io.savemat(
                truth_dir / f"wider_{difficulty}_val.mat",
                {
                    "event_list": cells([event]),
                    "file_list": cells([cells(files)]),
                    "face_bbx_list": cells([boxes]),
                    "gt_list": cells([counted]),
                },
            )

        return [f"{event}/{file}.jpg" for file in files]

    return write


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """An unzipped single-build download."""
    package = tmp_path / "retinaface_mobilenet_0_25_w8a8"
    package.mkdir()
    (package / "retinaface_mobilenet_0_25_w8a8_mpk.tar.gz").touch()
    return package


def test_accuracy_scores_faces_in_original_pixels(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, write_wider: Callable, tmp_path: Path
) -> None:
    built = pyneat_runners(heads_for)
    accuracy = load_script("accuracy")
    # A 640x320 frame is letterboxed with 160 rows of padding above it.
    top = 160
    found = [truth_box(cell, top) for cell in FACE_CELLS]
    missed = [300.0, 20.0, 40.0, 40.0]
    # Easy counts the three found faces and the face of the image without detections. Medium ignores the third
    # found face. Hard adds a face the model misses.
    write_wider(
        (320, 640, 3, [*found, missed], ([0, 1, 2], [0, 1], [0, 1, 2, 3])),
        (320, 640, 0, [missed], ([0], [0], [0])),
    )
    mpk = tmp_path / "retinaface_mobilenet_0_25_w8a8_mpk.tar.gz"
    mpk.touch()
    output = tmp_path / "report"
    args = ["--mpk", f"model={mpk}", "--dataset", f"wider-face-val={tmp_path}", "--output", str(output)]

    assert accuracy.main(args) == 0

    assert_retinaface_options(sys.modules["pyneat"], 4096)
    # The frame reaches Neat in RGB order. Neat converts it to the BGR pixels RetinaFace takes.
    red, green, blue = built[0].inputs[0][0][0, 0].astype(int)
    assert red > 190 and abs(green - 120) < 10 and blue < 10
    report = json.loads((output / "model-report.json").read_text(encoding="utf-8"))
    dataset_report = report["datasets"]["wider-face-val"]
    assert (dataset_report["evaluated_samples"], dataset_report["available_samples"]) == (2, 2)
    assert dataset_report["details"]["detections"] == 3
    # Every detection finds a counted face or an ignored one, so each score is the share of counted faces found.
    assert dataset_report["metrics"] == pytest.approx(
        {"widerface_ap_easy": 3 / 4, "widerface_ap_medium": 2 / 3, "widerface_ap_hard": 3 / 5}
    )


def test_queued_predictions_match_infer_through_the_partial_tail(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, write_wider: Callable, package: Path
) -> None:
    pyneat_runners(heads_for)
    accuracy = load_script("accuracy")
    inference = load_script("inference")
    # Mixed geometry and an image without detections. Five images fill the queue of four and leave a tail.
    shapes = [(320, 640, 3), (640, 480, 0), (200, 300, 1), (640, 160, 2), (330, 470, 3)]
    names = write_wider(*((height, width, count, [], ([], [], [])) for height, width, count in shapes))
    image_dir = package.parent / "WIDER_val" / "images"

    with inference.RetinafaceMobilenet_0_25(package) as model:
        predictions, _ = accuracy.predict(model, image_dir, names)
        expected = [model.infer(accuracy.decode_rgb((image_dir / name).read_bytes())) for name in names]

    assert list(predictions) == names
    for name, faces in zip(names, expected, strict=True):
        np.testing.assert_array_equal(predictions[name], faces, strict=True)
    assert [len(predictions[name]) for name in names] == [3, 0, 1, 2, 3]
    # Best score first, in pixels of the 640x320 frame.
    np.testing.assert_allclose(
        predictions[names[0]], [face_row(cell, index, top=160) for index, cell in [(2, 50), (1, 40), (0, 30)]]
    )


def test_predict_stops_on_a_lost_result(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, write_wider: Callable, package: Path
) -> None:
    pyneat_runners(lambda frame: [] if round(int(frame[0, 0, 1]) / 40) == 2 else heads_for(frame))
    accuracy, inference = load_script("accuracy"), load_script("inference")
    names = write_wider(*((64, 64, count, [], ([], [], [])) for count in (1, 2, 3)))

    with inference.RetinafaceMobilenet_0_25(package) as model, pytest.raises(RuntimeError):
        accuracy.predict(model, package.parent / "WIDER_val" / "images", names)


def test_infer_maps_faces_to_the_frame_and_rejects_bad_heads(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, package: Path
) -> None:
    heads: list[np.ndarray] = []
    pyneat_runners(lambda frame: heads)
    # A 320x160 frame doubles into the input with 160 columns of padding on each side.
    frame = np.full((320, 160, 3), [200, 40, 0], np.uint8)
    heads[:] = heads_for(frame)

    with load_script("inference").RetinafaceMobilenet_0_25(package) as model:
        faces = model.infer(frame)
        for head in heads:
            head.fill(0)  # The runner writes its next result into the same buffers.

        heads[-1][0, 0, 1, 0] = np.nan
        with pytest.raises(RuntimeError, match="non-finite"):
            model.infer(frame)

        # The ONNX layout: every head but the 20x20x20 landmarks has another shape.
        heads[:] = [head.transpose(0, 3, 1, 2) for head in heads_for(frame)]
        with pytest.raises(RuntimeError, match="shape"):
            model.infer(frame)

        with pytest.raises(RuntimeError, match="9 output tensors"):
            heads.pop()
            model.infer(frame)

    assert faces.dtype == np.float32
    np.testing.assert_allclose(faces, [face_row(FACE_CELLS[0], 0, gain=(2, 2), left=160)])


def test_decode_applies_upstream_offsets_and_limits(load_script: Callable[[str], ModuleType]) -> None:
    model = load_script("inference").RetinafaceMobilenet_0_25
    landmarks, boxes, logits = (
        [np.zeros((1, cells, cells, 2 * values), np.float32) for cells in LEVEL_CELLS] for values in (10, 4, 2)
    )
    for level in logits:
        level[..., 1::2] = -10
    # One face on the coarsest level's second anchor, a 512-pixel square on the center of the cell at row 9,
    # column 10.
    logits[0][0, 9, 10, 3] = 3
    # Center offsets in tenths of the anchor, log sizes in fifths.
    boxes[0][0, 9, 10, 4:] = [1, -1, np.log(0.5) / 0.2, 0]
    landmarks[0][0, 9, 10, 10:12] = [-2, 2]  # The first point, in tenths of the anchor from its center.

    (face,) = model.decode([*landmarks, *boxes, *logits])

    x, y = 10.5 * 32 + 0.1 * 512, 9.5 * 32 - 0.1 * 512
    np.testing.assert_allclose(face[:5], [x - 128, y - 256, x + 128, y + 256, 1 / (1 + np.exp(-3))], rtol=1e-6)
    np.testing.assert_allclose(face[5:7], [10.5 * 32 - 0.2 * 512, 9.5 * 32 + 0.2 * 512], rtol=1e-6)

    # Every anchor a face: no score falls below the threshold, the best 5000 enter NMS and 750 at most come back.
    for level in logits:
        level[..., 1::2] = 3
    faces = model.decode([*landmarks, *boxes, *logits])
    assert len(faces) == model.MAX_FACES
    # A raised threshold drops them all.
    assert len(model.decode([*landmarks, *boxes, *logits], score_threshold=0.99)) == 0


def test_nms_drops_a_lower_scoring_face_that_overlaps_a_kept_one(load_script: Callable[[str], ModuleType]) -> None:
    model = load_script("inference").RetinafaceMobilenet_0_25
    # Sorted best first: the second box overlaps the first above IoU 0.4, the third below it, the fourth apart.
    boxes = np.array([[0, 0, 100, 100], [0, 0, 100, 50], [0, 0, 100, 39], [200, 200, 300, 300]], np.float64)

    assert model._nms(boxes).tolist() == [0, 2, 3]


def test_an_image_above_the_source_limit_is_shrunk_and_faces_map_to_its_pixels(
    load_script: Callable[[str], ModuleType], pyneat_runners: Callable, package: Path
) -> None:
    built = pyneat_runners(heads_for)
    inference = load_script("inference")
    # Twice Neat's largest source side.
    frame = np.full((8192, 16, 3), [200, 40, 0], np.uint8)

    with inference.RetinafaceMobilenet_0_25(package, max_frame_width=8192, max_frame_height=8192) as model:
        (face,) = model.infer(frame)

    assert built[0].inputs[0][0].shape == (4096, 8, 3)
    # Neat rounds the 1.25 columns of the letterboxed 8x4096 frame up to 2, so the 16 columns of the frame map to 2.
    resized_width = 2
    gain = (resized_width / 16, IMAGE_SIZE / 8192)
    left = (IMAGE_SIZE - resized_width) // 2
    np.testing.assert_allclose(face, face_row(FACE_CELLS[0], 0, gain=gain, left=left), rtol=1e-5)


def test_inference_cli_prints_confident_faces_for_an_image_above_720p(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    write_wider: Callable,
    package: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = pyneat_runners(heads_for)
    (name,) = write_wider((1280, 1280, 3, [], ([], [], [])))
    inference = load_script("inference")
    arguments = ["--model-package-dir", str(package), "--input", str(package.parent / "WIDER_val" / "images" / name)]

    assert inference.main(arguments) == 0

    # The frame is twice the input. Scores are 0.953, 0.982 and 0.881, all above the display threshold.
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "score=0.982 box=[872.0, 792.0, 904.0, 824.0] landmarks=" + " ".join(["(888.0, 808.0)"] * 5)
    assert [line.split()[0] for line in lines] == ["score=0.982", "score=0.953", "score=0.881"]
    assert built[0].inputs[0][0].shape == (1280, 1280, 3)


def test_average_precision_follows_the_benchmark_rules(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("scipy.io")
    helpers = load_script("utils.accuracy_helpers")
    boxes = {
        "a": np.array([[0, 0, 10, 10], [100, 0, 10, 10], [200, 0, 10, 10]], np.float64),
        "b": np.array([[0, 0, 10, 10]], np.float64),
    }
    counted = {"a": np.array([0, 2]), "b": np.array([0])}
    # Image a, best first: a counted face, the same face again, the ignored face, nothing, and the last counted face.
    # Image b has a counted face and no detection, so its face counts among the three that recall divides by.
    predictions = {
        "a": np.array(
            [
                [0, 0, 10, 10, 0.9],
                [1, 0, 11, 10, 0.8],
                [100, 0, 110, 10, 0.7],
                [300, 300, 310, 310, 0.6],
                [200, 0, 210, 10, 0.5],
            ],
            np.float32,
        ),
        "b": np.zeros((0, 5), np.float32),
    }

    score = helpers.average_precision(predictions, boxes, counted, ["a", "b"], faces=3)

    # One of three counted faces is found at precision 1. The second comes after a repeat and a miss, which count
    # against precision, and the detection on the ignored face, which does not: two found out of four.
    assert score == pytest.approx(1 / 3 * 1 + 1 / 3 * 2 / 4)


def test_an_image_without_detections_scores_the_placeholder_box(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("scipy.io")
    accuracy = load_script("accuracy")
    # The image's only face is the placeholder's own box, [10, 10] to [30, 30], and counts on every difficulty.
    boxes = {"a": np.array([[10, 10, 20, 20]], np.float64)}
    counted = dict.fromkeys(accuracy.METRICS.values(), {"a": np.array([0])})
    predictions = {"a": np.zeros((0, 15), np.float32)}

    stats, _ = accuracy.evaluate(accuracy.GroundTruth(boxes, counted), predictions, ["a"])

    # The placeholder is the run's only score, so it ranks at every threshold and finds the face.
    assert stats == pytest.approx(dict.fromkeys(accuracy.METRICS, 1.0))


def test_iou_counts_both_edge_pixels(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("scipy.io")
    helpers = load_script("utils.accuracy_helpers")

    # Boxes of 10 and 20 pixels on a side by the benchmark's count, sharing a 10x10 corner.
    iou = helpers.pixel_iou(np.array([[0.0, 0, 9, 9]]), np.array([[0.0, 0, 19, 19]]))

    assert iou == pytest.approx(100 / 400)


@pytest.mark.parametrize(("width", "height"), [(1024, 682), (682, 1024), (640, 640), (333, 1), (1024, 5541)])
def test_restore_undoes_the_letterbox_the_baseline_builds(
    load_script: Callable[[str], ModuleType], width: int, height: int
) -> None:
    pytest.importorskip("cv2")
    from model_report import preproc

    model = load_script("inference").RetinafaceMobilenet_0_25
    source_width, source_height = model.source_size(width, height)
    _, resized, (left, top, _, _) = preproc.letterbox_geometry(source_width, source_height, IMAGE_SIZE)
    right, bottom = left + resized[0], top + resized[1]
    # The image's own corners in the letterbox, as a box and as two landmark points.
    row = np.array([[left, top, right, bottom, 0.5, left, top, right, bottom]], np.float32)

    restored = model.restore(row, width, height)

    np.testing.assert_allclose(restored, [[0, 0, width, height, 0.5, 0, 0, width, height]], atol=1e-3)


def test_baseline_scores_the_fp32_heads_with_the_class_decoder(
    load_script: Callable[[str], ModuleType], write_wider: Callable, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    cv2 = pytest.importorskip("cv2")
    baseline = load_script("baseline_accuracy")
    (name,) = write_wider((320, 640, 2, [], ([], [], [])))
    seen = []

    def run_heads(session: Any, surgery: ModuleType, image: np.ndarray) -> list[np.ndarray]:
        seen.append(image)
        # The FP32 graph returns the ONNX layout, which the package transposes.
        return [head.transpose(0, 3, 1, 2) for head in heads_for(np.full((1, 1, 3), [200, 80, 0], np.uint8))]

    monkeypatch.setattr(baseline.onnx_baseline, "run_heads", run_heads)

    predictions = baseline.predict(MagicMock(), tmp_path / "WIDER_val" / "images", [name])

    # NCHW BGR minus the mean: the red plane is last, and the gray 114 padding above the image is below each mean.
    (image,) = seen
    assert image.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE) and image.dtype == np.float32
    np.testing.assert_allclose(image[0, :, 0, 0], [114 - 104, 114 - 117, 114 - 123])
    bgr = cv2.imread(str(tmp_path / "WIDER_val" / "images" / name))[0, 0]
    np.testing.assert_allclose(image[0, :, 320, 320], bgr - np.array([104, 117, 123]))
    np.testing.assert_allclose(
        predictions[name], [face_row(cell, index, top=160) for index, cell in [(1, 40), (0, 30)]], rtol=1e-6
    )
