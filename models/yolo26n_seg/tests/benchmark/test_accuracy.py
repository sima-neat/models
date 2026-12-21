from __future__ import annotations

import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["coco-2017-val"]["evaluated_samples"] == 5000


# Host checks for what the DevKit run cannot show: masks placed on the image, the queued loop matching infer(), the
# baseline's stand-in for BoxDecode, and the standalone command a customer runs on one image.


def decoded_for(frame: np.ndarray) -> list[np.ndarray]:
    """Native boxes and masks that depend on the frame: as many as its first red value, inset by 2 and 4 pixels."""
    height, width = frame.shape[:2]
    count = int(frame[0, 0, 0])
    boxes = np.array([[2, 4, width - 2, height - 4, count / 1024, 79]] * count, np.float32).reshape(count, 6)
    masks = np.zeros((count, 160, 160), np.uint8)
    masks[:, :, :80] = 255

    return [boxes, masks]


@pytest.fixture
def inference(pyneat_runners: Callable, load_script: Callable[[str], ModuleType]) -> ModuleType:
    """inference.py on the shared host runners, whose two outputs pass through Neat's segmentation decode."""
    pytest.importorskip("cv2")
    pyneat_runners(decoded_for)
    sys.modules["pyneat"].decode_segmentation.side_effect = lambda outputs, clamp_to, strict: [
        SimpleNamespace(boxes=outputs[0], masks=outputs[1])
    ]
    return load_script("inference")


@pytest.fixture
def accuracy_script(
    inference: ModuleType, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> ModuleType:
    module = load_script("accuracy")
    # Uncompressed RLEs stand in for faster_coco_eval's compressed ones.
    monkeypatch.setattr(module.mask_util, "frPyObjects", lambda rles, height, width: rles)
    # Threads stand in for the spawned mask processes, which cannot see the PyNeat stand-in.
    monkeypatch.setattr(module, "ProcessPoolExecutor", lambda workers, mp_context: ThreadPoolExecutor(workers))
    return module


@pytest.fixture
def model_package_dir(tmp_path: Path) -> Path:
    """An unzipped single-build download."""
    package = tmp_path / "yolo26n_seg_w16a16"
    package.mkdir()
    (package / "yolo26n_seg_w16a16_mpk.tar.gz").touch()
    return package


@pytest.fixture
def coco_images(tmp_path: Path) -> Callable[..., list[dict]]:
    """Write one PNG per (height, width, first channel) to tmp_path/val2017 and return COCO records with IDs from 1."""
    cv2 = pytest.importorskip("cv2")
    image_dir = tmp_path / "val2017"
    image_dir.mkdir()

    def write(*shapes: tuple[int, int, int]) -> list[dict]:
        records = []
        for image_id, (height, width, value) in enumerate(shapes, start=1):
            name = f"{image_id:012d}.png"
            assert cv2.imwrite(str(image_dir / name), np.full((height, width, 3), [1, 2, value], np.uint8))
            records.append({"id": image_id, "file_name": name, "width": width, "height": height})
        return records

    return write


def _rle_image(rle: dict) -> np.ndarray:
    """Expand an uncompressed column-major COCO RLE, background first."""
    height, width = rle["size"]
    values = np.repeat(np.arange(len(rle["counts"])) % 2, rle["counts"]).astype(bool)
    return values.reshape(width, height).T


def test_restored_masks_undo_the_letterbox_inside_each_box(inference: ModuleType) -> None:
    # A 1280x722 image fills 640x361 input pixels below 139 rows of padding, so one mask cell spans 8 image pixels.
    width, height = 1280, 722
    columns, rows = np.meshgrid(np.arange(160) + 0.5, np.arange(160) + 0.5)
    # Half probability falls on image column 400 in the first mask and on image row 200 in the second.
    ramps = np.stack([127.5 + 8 * (columns - 400 / 8), 127.5 + 8 * (rows - (200 / 2 + 139) / 4)])
    ramps = np.concatenate([ramps, np.full((2, 160, 160), 255)]).clip(0, 255).astype(np.uint8)
    boxes = np.array(
        [[300, 100, 500, 110, 0.9, 0], [10, 150, 20, 250, 0.8, 0], [0, 0, width, height, 0.7, 0], [9, 5, 9, 8, 0.6, 0]],
        np.float32,
    )

    first, second, whole, empty = inference.Yolo26nSeg.restore_masks(boxes, ramps, width, height)

    assert (first.shape, second.shape, empty.shape) == ((10, 200), (100, 10), (3, 0))
    assert {mask.dtype for mask in (first, second, whole, empty)} == {np.dtype(bool)}
    np.testing.assert_allclose(first.sum(axis=1), 100, atol=1)
    assert first[:, -1].all() and not first[:, 0].any()
    np.testing.assert_allclose(second.sum(axis=0), 50, atol=1)
    assert whole.shape == (height, width) and whole.all()


def test_baseline_decodes_heads_as_the_native_decoder_does(inference: ModuleType) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("faster_coco_eval")
    from model_report import boxdecode, yolo_instance_baseline

    heads = [np.zeros((1, channels, size, size), np.float32) for channels in (4, 80, 32) for size in (80, 40, 20)]
    prototypes = np.zeros((1, 32, 160, 160), np.float32)
    prototypes[0, 5] = 1.0
    for logits in heads[3:6]:
        logits[:] = -20.0
    # Stride 16, row 15, column 20: distances of 1, 2, 3 and 4 cells around (20.5, 15.5) give (312, 216, 376, 312).
    heads[1][0, :, 15, 20] = [1, 2, 3, 4]
    # Both classes pass the threshold, and the cell keeps only the better one.
    heads[4][0, [2, 7], 15, 20] = [3.0, 2.0]
    heads[7][0, 5, 15, 20] = 1.0
    selection = boxdecode.Selection(300, 0.001)

    boxes, masks = yolo_instance_baseline.decode_yolo26_segmentation(
        [*heads, prototypes], (8, 16, 32), selection, 640, 480
    )

    np.testing.assert_allclose(boxes, [[312, 136, 376, 232, 1 / (1 + np.exp(-3)), 2]], rtol=1e-6)
    expected = np.zeros((1, 160, 160), np.uint8)
    expected[0, 54:78, 78:94] = int(255 / (1 + np.exp(-1)))
    np.testing.assert_array_equal(masks, expected, strict=True)


def test_cli_prints_detections_above_the_display_score(
    inference: ModuleType,
    model_package_dir: Path,
    coco_images: Callable[..., list[dict]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (record,) = coco_images((800, 1400, 3))
    image = model_package_dir.parent / "val2017" / record["file_name"]
    argv = ["--model-package-dir", str(model_package_dir), "--input", str(image)]

    assert inference.main(argv) == 0
    assert capsys.readouterr().out == ""

    monkeypatch.setattr(inference, "DISPLAY_SCORE", 0.002)
    assert inference.main(argv) == 0
    # The left half of the image, columns 2 to 700, over rows 4 to 796.
    assert capsys.readouterr().out == "class=79 score=0.003 box=[2.0, 4.0, 1398.0, 796.0] mask_pixels=552816\n" * 3


@pytest.mark.parametrize("bad_limit", [0, -1, True])
def test_constructor_rejects_invalid_frame_limits(
    inference: ModuleType, model_package_dir: Path, bad_limit: int
) -> None:
    with pytest.raises(ValueError, match="max_frame_width"):
        inference.Yolo26nSeg(model_package_dir, max_frame_width=bad_limit)
    with pytest.raises(ValueError, match="max_frame_height"):
        inference.Yolo26nSeg(model_package_dir, max_frame_height=bad_limit)


@pytest.mark.parametrize(("rows", "columns"), [((2, 6), (3, 8)), ((3, 7), (6, 9))])
def test_run_lengths_encode_column_major_with_background_first(
    accuracy_script: ModuleType, rows: tuple[int, int], columns: tuple[int, int]
) -> None:
    rng = np.random.default_rng(0)
    image = np.zeros((7, 9), dtype=bool)
    region = (slice(*rows), slice(*columns))
    image[region] = rng.random((rows[1] - rows[0], columns[1] - columns[0])) > 0.4
    # Runs that start the region and reach its end: the bottom row, before or at the image's last pixel.
    image[rows[0], columns[0]] = image[rows[1] - 1, columns[1] - 1] = True

    counts = accuracy_script.run_lengths(image[region], rows[0], columns[0], 7, 9)

    assert sum(counts) == 63 and all(counts[1:])
    np.testing.assert_array_equal(_rle_image({"size": [7, 9], "counts": counts}), image)
    assert accuracy_script.run_lengths(np.zeros((0, 0), bool), 0, 0, 7, 9) == [63]


def test_queued_coco_results_match_infer_and_score_images_without_detections(
    inference: ModuleType,
    accuracy_script: ModuleType,
    coco_images: Callable[..., list[dict]],
    model_package_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mixed geometry, an image without detections, and one image past the queue depth.
    records = coco_images((32, 48, 1), (40, 24, 0), (20, 30, 7), (64, 16, 2), (33, 47, 5))
    (mpk,) = model_package_dir.glob("*_mpk.tar.gz")
    categories = np.array([*range(1, 80), 90])

    truth = MagicMock()
    truth.getImgIds.return_value = [record["id"] for record in records]
    truth.getCatIds.return_value = categories
    truth.loadImgs.return_value = records
    monkeypatch.setattr(accuracy_script, "VAL2017_IMAGES", len(records))
    monkeypatch.setattr(accuracy_script, "COCO", lambda annotations: truth)
    scored = {}

    def scorer(ground_truth, results, iou_type, print_function):
        evaluator = MagicMock()
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.stats_as_dict = dict.fromkeys(accuracy_script.METRICS[iou_type].values(), 0.5)
        evaluator.evaluate.side_effect = lambda: scored.update({iou_type: evaluator.params.imgIds})
        return evaluator

    monkeypatch.setattr(accuracy_script, "COCOeval_faster", scorer)
    argv = ["--mpk", f"model={mpk}", "--dataset", f"coco-2017-val={tmp_path}", "--output", str(tmp_path / "report")]

    assert accuracy_script.main(argv) == 0

    # Image 2 has no detections, and both scorers still count it against recall.
    assert scored == {"segm": [1, 2, 3, 4, 5], "bbox": [1, 2, 3, 4, 5]}
    report = json.loads((tmp_path / "report" / "model-report.json").read_text())
    assert report["datasets"]["coco-2017-val"]["evaluated_samples"] == 5

    (results,) = truth.loadRes.call_args.args
    rows = iter(results)
    with inference.Yolo26nSeg(model_package_dir) as model:
        for record in records:
            image = accuracy_script.decode_image((tmp_path / "val2017" / record["file_name"]).read_bytes())
            segmentations = model.infer(image)
            for (x1, y1, x2, y2, score, _), mask in zip(segmentations.boxes, segmentations.masks, strict=True):
                row = next(rows)
                assert (row["image_id"], row["category_id"], row["score"]) == (record["id"], 90, score)
                assert row["bbox"] == [x1, y1, x2 - x1, y2 - y1]
                expected = np.zeros(image.shape[:2], bool)
                expected[int(y1) : int(y2), int(x1) : int(x2)] = mask
                assert expected.any()
                np.testing.assert_array_equal(_rle_image(row["segmentation"]), expected)
    assert next(rows, None) is None
