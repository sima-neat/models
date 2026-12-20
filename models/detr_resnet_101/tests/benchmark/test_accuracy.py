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


# Host checks for what the DevKit run cannot show: the scorer's settings and units, the queued loop matching infer(),
# and the standalone command on one image.


def boxes_for(frame: np.ndarray) -> list[np.ndarray]:
    """Decoded detections that depend on the frame: as many boxes as its first red value, sized to the frame."""
    height, width = frame.shape[:2]
    count = int(frame[0, 0, 0])
    boxes = np.array([[1, 2, width - 1, height - 2, count / 1024, 90]] * count, np.float32)

    return [boxes.reshape(count, 6)]


@pytest.fixture
def runners(pyneat_runners: Callable) -> Callable[..., list[Any]]:
    """The shared host runners, with RGB tensors and Neat's DETR box decode passed through."""

    def running(predict: Callable[..., list[Any]]) -> list[Any]:
        built = pyneat_runners(predict)
        pyneat = sys.modules["pyneat"]
        pyneat.decode_bbox.side_effect = lambda outputs, *, top_k, strict: outputs
        return built

    return running


@pytest.fixture
def write_images(tmp_path: Path) -> Callable[..., list[dict]]:
    """Write one PNG per (height, width, red value) and return COCO image records numbered from 1."""
    image = pytest.importorskip("PIL.Image")
    image_dir = tmp_path / "val2017"
    image_dir.mkdir()

    def write(*shapes: tuple[int, int, int]) -> list[dict]:
        records = []
        for image_id, (height, width, red) in enumerate(shapes, start=1):
            name = f"{image_id:012d}.png"
            image.fromarray(np.full((height, width, 3), [red, 2, 1], np.uint8)).save(image_dir / name)
            records.append({"id": image_id, "file_name": name, "width": width, "height": height})
        return records

    return write


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """An unzipped single-build download."""
    package = tmp_path / "detr_resnet_101_w8a8_mixed"
    package.mkdir()
    (package / "detr_resnet_101_w8a8_mixed_mpk.tar.gz").touch()
    return package


def test_accuracy_scores_every_public_prediction(
    load_script: Callable[[str], ModuleType],
    runners: Callable,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    image = pytest.importorskip("PIL.Image")
    # More than ten low-scoring detections, sparse ID 90 and an unused slot reach the decoder's output.
    native = np.array([[2, 4, 18, 30, 0.0001, 90]] * 11 + [[2, 4, 18, 30, 0.9, 12]], np.float32)
    # The black second image gets no detections.
    built = runners(lambda frame: [native if frame.any() else native[:0]])
    accuracy = load_script("accuracy")
    image_dir = tmp_path / "val2017"
    image_dir.mkdir()
    rgb = np.random.default_rng(1).integers(0, 256, (32, 48, 3), dtype=np.uint8)
    image.fromarray(rgb).save(image_dir / "image.png")
    image.fromarray(np.zeros_like(rgb)).save(image_dir / "black.png")
    truth = MagicMock()
    truth.getImgIds.return_value = [42, 43]
    truth.loadImgs.return_value = [
        {"id": 42, "file_name": "image.png", "width": 48, "height": 32},
        {"id": 43, "file_name": "black.png", "width": 48, "height": 32},
    ]
    monkeypatch.setattr(accuracy, "COCO", lambda path: truth)
    scorer = MagicMock()
    scorer.params.maxDets = [1, 10, 100]
    scorer.stats_as_dict = dict.fromkeys(accuracy.METRICS.values(), 0.5)
    monkeypatch.setattr(accuracy, "COCOeval_faster", MagicMock(return_value=scorer))
    pyneat = sys.modules["pyneat"]
    mpk = tmp_path / "detr_resnet_101_w8a8_mixed_mpk.tar.gz"
    mpk.touch()
    args = ["--mpk", f"model={mpk}", "--dataset", f"coco-2017-val={tmp_path}", "--output", str(tmp_path)]

    assert accuracy.main(args) == 0

    options = pyneat.ModelOptions.return_value
    assert options.decode_type == pyneat.BoxDecodeType.Detr
    assert (options.top_k, options.score_threshold) == (100, 0.0)
    assert options.preprocess.resize.mode == pyneat.ResizeMode.Stretch
    assert options.preprocess.preset == pyneat.NormalizePreset.ImageNet
    np.testing.assert_array_equal(built[0].inputs[0][0], rgb, strict=True)
    # Corners become COCO widths and heights in image pixels. The unused slot 12 is dropped.
    np.testing.assert_allclose(truth.loadRes.call_args.args[0], [[42, 2, 4, 16, 26, 0.0001, 90]] * 11, rtol=1e-6)
    # The image without detections stays in the scored population.
    assert scorer.params.imgIds == [42, 43]
    out = capsys.readouterr().out
    assert json.loads(out.splitlines()[-1]) == dict.fromkeys(accuracy.METRICS, 0.5)
    details = json.loads((tmp_path / "model-report.json").read_text())["datasets"]["coco-2017-val"]["details"]
    assert details["detections"] == 11


def test_queued_predictions_match_infer_through_the_partial_tail(
    load_script: Callable[[str], ModuleType], runners: Callable, write_images: Callable, package: Path
) -> None:
    runners(boxes_for)
    accuracy, inference = load_script("accuracy"), load_script("inference")
    # Mixed geometry and an image without detections; five images fill the queue of four and leave a tail.
    records = write_images((32, 48, 1), (40, 24, 0), (20, 30, 7), (64, 16, 2), (33, 47, 5))
    image_dir = package.parent / "val2017"

    with inference.DetrResnet101(package) as model:
        rows, _ = accuracy.predict(model, image_dir, records)
        frames = [accuracy.read_rgb(image_dir / record["file_name"], record) for record in records]
        expected = [accuracy.coco_rows(model.infer(frame), record["id"]) for record, frame in zip(records, frames)]

    np.testing.assert_array_equal(rows, np.concatenate(expected), strict=True)
    assert np.unique(rows[:, 0]).tolist() == [1, 3, 4, 5]
    np.testing.assert_allclose(rows[0, 1:], [1, 2, 46, 28, 1 / 1024, 90], rtol=1e-6)


def test_inference_cli_prints_detections_for_an_image_above_720p(
    load_script: Callable[[str], ModuleType],
    runners: Callable,
    write_images: Callable,
    package: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("cv2")
    built = runners(boxes_for)
    (record,) = write_images((1100, 1400, 3))
    image = package.parent / "val2017" / record["file_name"]

    assert load_script("inference").main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    assert capsys.readouterr().out == "class=90 score=0.003 box=[1.0, 2.0, 1399.0, 1098.0]\n" * 3
    preprocess = sys.modules["pyneat"].ModelOptions.return_value.preprocess
    assert (preprocess.input_max_width, preprocess.input_max_height) == (1400, 1100)
    np.testing.assert_array_equal(built[0].inputs[0][0][0, 0], [3, 2, 1])


def test_image_readers_keep_the_same_rgb_pixels_and_ignore_exif_rotation(load_script, tmp_path) -> None:
    pytest.importorskip("cv2")
    image = pytest.importorskip("PIL.Image")
    from model_inputs import frame

    path = tmp_path / "rotated.png"
    exif = image.Exif()
    exif[274] = 6  # Display rotated 90 degrees clockwise. COCO uses the stored dimensions.
    pixels = np.random.default_rng(0).integers(0, 256, (42, 93, 3), dtype=np.uint8)
    image.fromarray(pixels).save(path, exif=exif)

    application = load_script("inference")._read_rgb(path)
    scored = load_script("accuracy").read_rgb(path, {"width": 93, "height": 42})
    benchmark = frame.read_rgb(path)

    np.testing.assert_array_equal(scored, pixels, strict=True)
    np.testing.assert_array_equal(application, pixels, strict=True)
    np.testing.assert_array_equal(benchmark, pixels, strict=True)


# The FP32 reference keeps its own preprocessing and decoding, and shares the image sample and COCO scoring.


@pytest.fixture
def baseline(load_script: Callable[[str], ModuleType]) -> ModuleType:
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    return load_script("fp32_baseline_accuracy")


def test_fp32_preprocessing_matches_calibration(baseline, load_script, tmp_path) -> None:
    image = pytest.importorskip("PIL.Image")
    path = tmp_path / "image.png"
    image.fromarray(np.random.default_rng(2).integers(0, 256, (37, 81, 3), dtype=np.uint8)).save(path)
    content = path.read_bytes()

    prepared = baseline.preprocess(content)

    np.testing.assert_allclose(prepared, load_script("calibration").preprocess_image(content), rtol=0, atol=1e-6)


def test_fp32_each_query_keeps_its_best_class_other_than_no_object(baseline) -> None:
    logits = np.zeros((1, baseline.QUERY_COUNT, baseline.CLASSES), dtype=np.float32)
    logits[0, 0, 17] = 4.0
    # "No object" wins this query, so the detection takes the best real class and a low score.
    logits[0, 1, -1], logits[0, 1, 3] = 9.0, 2.0
    boxes = np.full((1, baseline.QUERY_COUNT, 4), 0.5, dtype=np.float32)

    rows = baseline.decode(logits, boxes, image_id=7, width=640, height=480)

    assert rows.shape == (baseline.QUERY_COUNT, 7)
    assert rows[0, 6] == 17 and rows[1, 6] == 3
    probabilities = np.exp(logits[0, 1]) / np.exp(logits[0, 1]).sum()
    assert rows[1, 5] == pytest.approx(probabilities[3])
    assert rows[0, 5] > rows[1, 5]


def test_fp32_boxes_map_from_fractions_of_the_stretched_input_to_image_pixels(baseline) -> None:
    logits = np.zeros((1, baseline.QUERY_COUNT, baseline.CLASSES), dtype=np.float32)
    boxes = np.zeros((1, baseline.QUERY_COUNT, 4), dtype=np.float32)
    # The box (100, 150) to (500, 270) in pixels of an 800x600 image, as fractions of the image.
    x1, y1, x2, y2 = 100 / 800, 150 / 600, 500 / 800, 270 / 600
    boxes[0, 0] = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]

    (x, y, w, h) = baseline.decode(logits, boxes, image_id=1, width=800, height=600)[0, 1:5]

    assert (x, y, w, h) == pytest.approx((100.0, 150.0, 400.0, 120.0), abs=1e-3)


def test_fp32_baseline_feeds_the_onnx_the_nchw_image_and_reads_both_outputs(baseline, tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    helper = onnx.helper
    # logits echo the NCHW input and box_logits undo the transpose, so each output shows the layout it received.
    nodes = [
        helper.make_node("Identity", ["input"], ["logits"]),
        helper.make_node("Transpose", ["input"], ["box_logits"], perm=[0, 2, 3, 1]),
    ]
    graph = helper.make_graph(
        nodes,
        "layout",
        [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, 2, 4])],
        [
            helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 3, 2, 4]),
            helper.make_tensor_value_info("box_logits", onnx.TensorProto.FLOAT, [1, 2, 4, 3]),
        ],
    )
    model = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10), model)
    image = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)

    logits, boxes = baseline.onnx_inference(model)(image)

    np.testing.assert_array_equal(logits, image.transpose(2, 0, 1)[None])
    np.testing.assert_allclose(boxes, 1 / (1 + np.exp(-image[None])), rtol=1e-6)


def test_fp32_predict_decodes_each_record_in_dataset_order(baseline, monkeypatch, tmp_path) -> None:
    records = [{"id": i, "file_name": f"{i}.jpg", "width": 10 * i, "height": 5} for i in (1, 2, 3)]
    for record in records:
        (tmp_path / record["file_name"]).write_bytes(str(record["id"]).encode())
    monkeypatch.setattr(baseline, "preprocess", lambda content: int(content))
    logits = np.zeros((1, 100, 92), np.float32)

    def infer(image: int) -> tuple[np.ndarray, np.ndarray]:
        return logits, np.full((1, 100, 4), image / 10, np.float32)

    rows = baseline.predict(infer, tmp_path, records)

    assert rows.shape == (300, 7)
    assert rows[::100, 0].tolist() == [1, 2, 3]
    np.testing.assert_allclose(rows[::100, 3], [0.1 * 10, 0.2 * 20, 0.3 * 30], rtol=1e-6)
