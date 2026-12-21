from __future__ import annotations

import sys
import weakref
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

CLASS = "RfDetrMedium"
# Proposals the backbone scores, before the CPU keeps the decoder's QUERY_COUNT.
PROPOSALS = 1296
MPKS = ("rf_detr_medium_w8a8_backbone_mpk.tar.gz", "rf_detr_medium_w8a8_decoder_mpk.tar.gz")
OTHER_DECODER = "rf_detr_medium_w16_decoder_mpk.tar.gz"


def write_package(directory: Path, *names: str) -> Path:
    """An extracted package folder holding empty MPKs with these names."""
    directory.mkdir(exist_ok=True)
    for name in names:
        (directory / name).touch()
    return directory


@pytest.fixture
def package(tmp_path: Path) -> Path:
    return write_package(tmp_path / "package", *MPKS)


@pytest.fixture
def outputs() -> tuple[np.ndarray, np.ndarray]:
    """Decoder outputs where query 0 finds category 1 and, scoring higher, unused category 12."""
    dets = np.zeros((1, 300, 4), dtype=np.float32)
    labels = np.full((1, 300, 91), -20.0, dtype=np.float32)
    dets[0, 0] = [0.5, 0.5, 0.4, 0.2]
    labels[0, 0, [1, 12]] = [3.0, 4.0]
    return dets, labels


def test_cpu_proposals_match_calibration(load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("PIL")
    detector = getattr(load_script("inference"), CLASS)
    calibration = load_script("calibration")
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(1, PROPOSALS)).astype(np.float32)
    scores[0, :3] = 100.0  # Equal scores keep the lower proposal index first.
    boxes = rng.uniform(size=(1, PROPOSALS, 4)).astype(np.float32)

    selected = detector.select_top_proposals(scores, boxes)

    assert detector.QUERY_COUNT == calibration.QUERY_COUNT
    np.testing.assert_array_equal(selected, calibration.select_top_proposals(scores, boxes))


def test_decode_ranks_300_pairs_before_dropping_unused_categories(load_script, outputs) -> None:
    detector = getattr(load_script("inference"), CLASS)
    dets, labels = outputs

    kept = detector.decode_boxes(dets, labels, 100, 200, top_k=1, score_threshold=0.001)
    labels[0, :, 12] = 4.0  # 300 unused pairs now outrank category 1.
    crowded_out = detector.decode_boxes(dets, labels, 100, 200, top_k=300, score_threshold=0.001)

    np.testing.assert_allclose(kept, [[30, 80, 70, 120, 1 / (1 + np.exp(-3.0)), 1]], rtol=1e-5)
    assert crowded_out.shape == (0, 6)


def test_decode_clips_corners_and_drops_empty_boxes_before_the_limit(load_script, outputs) -> None:
    detector = getattr(load_script("inference"), CLASS)
    dets, labels = outputs
    dets[0, 0] = [0.5, 0.5, 1.5, 1.5]
    labels[0, 1, 2] = 5.0  # Higher score, zero area.

    boxes = detector.decode_boxes(dets, labels, 100, 200, top_k=1, score_threshold=0.001)

    np.testing.assert_array_equal(boxes[:, :4], [[0, 0, 100, 200]])


def test_decode_rejects_boolean_score_threshold(load_script, outputs) -> None:
    detector = getattr(load_script("inference"), CLASS)
    dets, labels = outputs

    with pytest.raises(ValueError, match="score_threshold"):
        detector.decode_boxes(dets, labels, 100, 200, score_threshold=True)


def test_package_rejects_components_from_different_builds(load_script, tmp_path) -> None:
    detector = getattr(load_script("inference"), CLASS)
    with pytest.raises(ValueError, match="different builds"):
        detector._find_mpks(write_package(tmp_path / "package", MPKS[0], OTHER_DECODER))


def fake_detr_focal(outputs: list[Any]) -> list[Any]:
    """Stand in for Neat's DetrFocal BoxDecode on the 65,536x65,536 virtual canvas."""
    dets = outputs[0].to_numpy(copy=False)
    labels = outputs[1].to_numpy(copy=False)
    scores = (1.0 / (1.0 + np.exp(-np.clip(labels[0], -80, 80)))).ravel()
    order = np.argsort(-scores, kind="stable")[:300]
    cx, cy, w, h = dets[0, order // 91].T
    canvas = 65_536
    x1 = np.clip((cx - w / 2) * canvas, 0, canvas)
    y1 = np.clip((cy - h / 2) * canvas, 0, canvas)
    x2 = np.clip((cx + w / 2) * canvas, 0, canvas)
    y2 = np.clip((cy + h / 2) * canvas, 0, canvas)
    decoded = np.stack([x1, y1, x2, y2, scores[order], (order % 91).astype(np.float32)], axis=1)
    return [FakeTensor(decoded.astype(np.float32))]


@pytest.fixture
def runtime(monkeypatch, outputs):
    """PyNeat whose backbone and decoder runners return the same output arrays on every run."""
    pyneat = MagicMock(__version__="test")
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    pyneat.decode_bbox.side_effect = lambda tensors, strict=True: fake_detr_focal(tensors)
    models = {"backbone": MagicMock(), "decoder": MagicMock()}
    pyneat.Model.side_effect = lambda path, *args: models[path.removesuffix("_mpk.tar.gz").rpartition("_")[2]]

    def tensor(array):
        return MagicMock(**{"to_numpy.return_value": array})

    scores = np.arange(PROPOSALS, dtype=np.float32)[None, :]
    boxes = np.ones((1, PROPOSALS, 4), dtype=np.float32)
    models["backbone"].build.return_value.run.return_value = [MagicMock(), tensor(scores), tensor(boxes)]
    models["decoder"].build.return_value.run.return_value = [tensor(array) for array in outputs]
    return pyneat


def test_detection_limit_does_not_change_decoder_proposals(load_script, runtime, outputs, package) -> None:
    outputs[1][0, 0, 90] = -6

    with getattr(load_script("inference"), CLASS)(package, top_k=1) as model:
        boxes = model.infer(np.zeros((200, 100, 3), np.uint8))

    assert boxes.shape == (1, 6)
    assert runtime.Tensor.from_numpy.call_args.args[0].shape == (1, 300, 4)


def test_cli_prints_the_detection_of_a_large_image(load_script, runtime, package, tmp_path, capsys) -> None:
    cv2 = pytest.importorskip("cv2")
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), np.zeros((800, 1400, 3), np.uint8))

    assert load_script("inference").main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    options = runtime.Model.call_args_list[0].args[1].preprocess
    assert (options.input_max_width, options.input_max_height) == (1400, 800)
    decoder = runtime.Model.call_args_list[1].args[1]
    assert decoder.decode_type == runtime.BoxDecodeType.DetrFocal
    assert (decoder.num_classes, decoder.top_k, decoder.score_threshold) == (91, 300, 0.0)
    assert (decoder.boxdecode_original_width, decoder.boxdecode_original_height) == (65_536, 65_536)
    assert "class=1 score=0.953 box=[420.0, 320.0, 980.0, 480.0]" in capsys.readouterr().out


def test_image_readers_keep_the_same_rgb_pixels_and_ignore_exif_rotation(load_script, tmp_path) -> None:
    pytest.importorskip("cv2")
    image = pytest.importorskip("PIL.Image")
    from model_inputs import frame

    path = tmp_path / "rotated.jpg"
    exif = image.Exif()
    exif[274] = 6  # Display rotated 90 degrees clockwise. COCO uses the stored dimensions.
    image.new("RGB", (93, 42), (190, 50, 10)).save(path, exif=exif)

    rgb = load_script("inference")._read_rgb(path)
    scored = load_script("accuracy").read_rgb(path, {"width": 93, "height": 42})
    benchmark = frame.read_rgb(path)

    assert rgb.shape == (42, 93, 3)
    np.testing.assert_allclose(rgb[0, 0], [190, 50, 10], atol=2)
    np.testing.assert_array_equal(scored, rgb, strict=True)
    np.testing.assert_array_equal(benchmark, rgb, strict=True)


class FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def to_numpy(self, copy: bool = True) -> np.ndarray:
        return self.array.copy() if copy else self.array

    def cvu(self) -> FakeTensor:
        return FakeTensor(self.array)


def fake_backbone(inputs: list[FakeTensor]) -> list[FakeTensor]:
    """Features and proposals that depend on the frame's pixels and geometry."""
    frame = inputs[0].array
    rng = np.random.default_rng([int(frame.sum()), *frame.shape])
    scores = rng.normal(size=(1, PROPOSALS)).astype(np.float32)
    boxes = rng.uniform(0.1, 0.9, size=(1, PROPOSALS, 4)).astype(np.float32)
    return [FakeTensor(np.float32([frame.mean()])), FakeTensor(scores), FakeTensor(boxes)]


def fake_decoder(inputs: list[FakeTensor]) -> list[FakeTensor]:
    """Boxes and logits that depend on the features and the proposals the CPU selected."""
    features, proposals = (tensor.array for tensor in inputs)
    rng = np.random.default_rng(proposals.view(np.uint32).ravel())
    labels = (rng.normal(-4, 3, size=(1, 300, 91)) + features[0] / 100).astype(np.float32)
    return [FakeTensor(proposals.copy()), FakeTensor(labels)]


class FakeRunner:
    """A queued runner that computes each result from its inputs only when pulled, so the caller must keep them."""

    def __init__(self, compute: Callable) -> None:
        self.compute = compute
        self.queue: deque[list[weakref.ref]] = deque()

    def run(self, inputs: list[FakeTensor], timeout_ms: int) -> list[FakeTensor]:
        return self.compute(inputs)

    def push(self, inputs: list[FakeTensor]) -> bool:
        self.queue.append([weakref.ref(tensor) for tensor in inputs])
        return True

    def pull(self, timeout_ms: int) -> SimpleNamespace | None:
        if not self.queue:
            return None
        inputs = [ref() for ref in self.queue.popleft()]
        assert None not in inputs, "an input was released before its result"
        return SimpleNamespace(tensors=self.compute(inputs))

    def close_input(self) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.fixture
def queued(monkeypatch) -> None:
    """PyNeat with fake tensors and input-dependent runners."""
    pyneat = MagicMock()
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    pyneat.Tensor.from_numpy.side_effect = lambda array, **_: FakeTensor(np.array(array))
    pyneat.decode_bbox.side_effect = lambda tensors, strict=True: fake_detr_focal(tensors)
    compute = {"backbone": fake_backbone, "decoder": fake_decoder}

    def model(path: str, *_: object) -> MagicMock:
        name = path.removesuffix("_mpk.tar.gz").rpartition("_")[2]
        return MagicMock(build=MagicMock(side_effect=lambda *args, **kwargs: FakeRunner(compute[name])))

    pyneat.Model.side_effect = model


# Mixed portrait, landscape and square frames.
SHAPES = [(48, 64), (64, 48), (30, 90), (90, 30), (40, 40), (55, 70), (70, 55), (33, 77), (77, 33)]


def write_images(directory: Path, count: int) -> list[dict]:
    cv2 = pytest.importorskip("cv2")
    directory.mkdir()
    rng = np.random.default_rng(0)
    records = []
    for index in range(count):
        height, width = SHAPES[index % len(SHAPES)]
        name = f"{index}.png"
        assert cv2.imwrite(str(directory / name), rng.integers(0, 256, (height, width, 3), np.uint8))
        records.append({"id": 100 + index, "file_name": name, "width": width, "height": height})
    return records


def test_queued_predictions_match_infer_in_dataset_order(load_script, queued, package, tmp_path) -> None:
    accuracy = load_script("accuracy")
    detector = getattr(load_script("inference"), CLASS)
    image_dir = tmp_path / "val2017"
    # More images than the prefetch window, ending with a partial queue.
    records = write_images(image_dir, 9)

    with detector(package) as model:
        detections, _ = accuracy.predict(model, image_dir, records)
    with detector(package) as model:
        images = [accuracy.read_rgb(image_dir / record["file_name"], record) for record in records]
        expected = [accuracy.coco_rows(model.infer(image), record["id"]) for record, image in zip(records, images)]

    np.testing.assert_array_equal(detections, np.concatenate(expected), strict=True)


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["coco-2017-val"]["evaluated_samples"] == 5000
