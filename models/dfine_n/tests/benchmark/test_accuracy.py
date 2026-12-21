"""Host checks of D-FINE Nano's inference class, CLI and queued accuracy loop; the board run is the measurement."""

from __future__ import annotations

import json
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

MPKS = ("dfine_n_w16a16_backbone_mpk.tar.gz", "dfine_n_w16a16_decoder_mpk.tar.gz")
OTHER_DECODER = "dfine_n_w8a8_mixed_w16a16_decoder_mpk.tar.gz"
COCO_CATEGORY_IDS = [
    *range(1, 12),
    *range(13, 26),
    27,
    28,
    *range(31, 45),
    *range(46, 66),
    67,
    70,
    *range(72, 83),
    *range(84, 91),
]


class FakeTensor:
    """A PyNeat tensor stand-in that hands out its array and carries the frame's preprocessing record."""

    def __init__(self, array: np.ndarray, preprocess: object = None) -> None:
        self.array = array
        self.semantic = SimpleNamespace(preprocess=preprocess)

    def to_numpy(self, copy: bool = True) -> np.ndarray:
        return self.array.copy() if copy else self.array


def write_package(directory: Path, *names: str) -> Path:
    """An extracted package folder holding empty MPKs with these names."""
    directory.mkdir(exist_ok=True)
    for name in names:
        (directory / name).touch()
    return directory


@pytest.fixture
def package(tmp_path) -> Path:
    return write_package(tmp_path / "package", *MPKS)


def fake_backbone(inputs: list[FakeTensor]) -> list[FakeTensor]:
    """Attention memory and 2,000 proposals that depend on the frame's pixels and geometry, with tied scores."""
    frame = inputs[0].array
    rng = np.random.default_rng([int(frame.sum()), *frame.shape])
    scores = rng.normal(size=(1, 2000)).astype(np.float32)
    scores[0, rng.choice(2000, 40, replace=False)] = scores.max()  # Ties keep the lower proposal index first.
    content = rng.normal(size=(1, 2000, 128)).astype(np.float32)
    references = rng.normal(size=(1, 2000, 4)).astype(np.float32)
    memory = np.full((1, 2000, 128), frame.mean(), np.float32)
    preprocess = ("frame", frame.shape)
    return [FakeTensor(array, preprocess) for array in (memory, content, scores, references)]


def fake_decoder(inputs: list[FakeTensor]) -> list[FakeTensor]:
    """Boxes from the selected references and logits from the selected content and the attention memory."""
    memory, content, references = (tensor.array for tensor in inputs)
    assert memory.shape == (1, 2000, 128) and content.shape == (1, 300, 128) and references.shape == (1, 300, 4)
    assert inputs[1].semantic.preprocess == inputs[0].semantic.preprocess
    boxes = (1 / (1 + np.exp(-references))).astype(np.float32)
    if inputs[0].semantic.preprocess[1][:2] == (40, 40):
        boxes[..., 2:] = 0  # A square frame finds nothing, a valid empty prediction.
    rng = np.random.default_rng(content.view(np.uint32).ravel()[:64])
    logits = (rng.normal(-4, 3, size=(1, 300, 80)) + memory[0, 0, 0] / 100).astype(np.float32)
    logits[0, :, 5] = -20  # Category ID 6 never ranks among the 300 best pairs.
    return [FakeTensor(boxes), FakeTensor(logits)]


class FakeRunner:
    """A runner that computes each result from its inputs only when pulled, so the caller must keep them."""

    def __init__(self, compute: Callable, check_buffers: Callable) -> None:
        self.check_buffers = check_buffers
        self.compute = compute
        self.queue: deque[list[weakref.ref]] = deque()

    def run(self, inputs: list[FakeTensor], timeout_ms: int) -> list[FakeTensor]:
        return self.compute(inputs)

    def push(self, inputs: list[FakeTensor]) -> bool:
        self.check_buffers()
        self.queue.append([weakref.ref(tensor) for tensor in inputs])
        return True

    def pull(self, timeout_ms: int) -> SimpleNamespace | None:
        self.check_buffers()
        if not self.queue:
            return None
        inputs = [ref() for ref in self.queue.popleft()]
        assert None not in inputs, "an input was released before its result"
        return SimpleNamespace(tensors=self.compute(inputs))

    def close_input(self) -> None:
        pass

    def close(self) -> None:
        pass


def fake_detr_focal(outputs: list[FakeTensor]) -> list[FakeTensor]:
    """Stand in for Neat's DetrFocal BoxDecode on the 65,536x65,536 virtual canvas."""
    boxes, logits = outputs[0].array, outputs[1].array
    scores = (1.0 / (1.0 + np.exp(-np.clip(logits[0], -80, 80)))).ravel()
    order = np.argsort(-scores, kind="stable")[:300]
    cx, cy, w, h = boxes[0, order // 80].T
    canvas = 65_536
    x1 = np.clip((cx - w / 2) * canvas, 0, canvas)
    y1 = np.clip((cy - h / 2) * canvas, 0, canvas)
    x2 = np.clip((cx + w / 2) * canvas, 0, canvas)
    y2 = np.clip((cy + h / 2) * canvas, 0, canvas)
    decoded = np.stack([x1, y1, x2, y2, scores[order], (order % 80).astype(np.float32)], axis=1)
    return [FakeTensor(decoded.astype(np.float32))]


@pytest.fixture
def runtime(monkeypatch):
    """pyneat with fake tensors and input-dependent runners that check a backbone output buffer is free."""
    pyneat = MagicMock(__version__="test")
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    pyneat.Tensor.from_numpy.side_effect = lambda array, **_: FakeTensor(np.array(array))
    pyneat.decode_bbox.side_effect = lambda outputs, strict=True: fake_detr_focal(outputs)
    state = SimpleNamespace(runners={"backbone": [], "decoder": []}, options={})
    compute = {"backbone": fake_backbone, "decoder": fake_decoder}

    def model(path: str, options: object) -> MagicMock:
        name = path.removesuffix("_mpk.tar.gz").rpartition("_")[2]
        state.options[name] = options

        def check_buffers() -> None:
            if name == "backbone" and state.runners["decoder"]:
                decoder = state.runners["decoder"][-1]
                if decoder.run_options is not None and decoder.queue:
                    assert len(decoder.queue) < decoder.run_options.queue_depth, "no free backbone output buffer"

        def build(inputs: list, run_options: object = None) -> FakeRunner:
            runner = FakeRunner(compute[name], check_buffers)
            runner.run_options = run_options
            state.runners[name].append(runner)
            return runner

        return MagicMock(build=MagicMock(side_effect=build))

    pyneat.Model.side_effect = model
    return pyneat, state


def frame(height: int, width: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), np.uint8)


def test_select_top_queries_matches_calibration_with_ties(load_script) -> None:
    pytest.importorskip("PIL")
    detector = load_script("inference").DfineN
    calibration = load_script("calibration")
    assert detector.QUERY_COUNT == calibration.QUERY_COUNT

    memory, content, scores, references = (tensor.array for tensor in fake_backbone([FakeTensor(frame(40, 60))]))
    selected = detector.select_top_queries(scores, content, references)
    expected = calibration.select_top_queries(scores, content, references)

    for actual, wanted in zip(selected, expected, strict=True):
        np.testing.assert_array_equal(actual, wanted, strict=True)
    order = np.argsort(-scores[0], kind="stable")[:300]
    np.testing.assert_array_equal(selected[1][0], references[0, order])
    assert not any(np.shares_memory(rows, source) for rows, source in zip(selected, (content, references)))


def test_decoder_inputs_forward_attention_memory_and_copy_the_selected_queries(load_script, runtime) -> None:
    detector = load_script("inference").DfineN
    outputs = fake_backbone([FakeTensor(frame(30, 50))])

    memory, content, references = detector.decoder_inputs(outputs)

    assert memory is outputs[0]
    order = np.argsort(-outputs[2].array[0], kind="stable")[:300]
    np.testing.assert_array_equal(content.array[0], outputs[1].array[0, order])
    np.testing.assert_array_equal(references.array[0], outputs[3].array[0, order])
    assert content.semantic.preprocess == references.semantic.preprocess == outputs[1].semantic.preprocess


def decoder_outputs(boxes: np.ndarray, logits: np.ndarray) -> list[FakeTensor]:
    return [FakeTensor(boxes), FakeTensor(logits)]


def test_decode_ranks_query_class_pairs_scales_clips_and_maps_category_ids(load_script) -> None:
    detector = load_script("inference").DfineN
    boxes = np.zeros((1, 300, 4), np.float32)
    logits = np.full((1, 300, 80), -20.0, np.float32)
    # Query 0: a centered box with two confident classes. Query 1: a box crossing the right edge.
    boxes[0, 0] = [0.5, 0.5, 0.5, 0.25]
    logits[0, 0, [3, 11]] = [2.0, 1.0]
    boxes[0, 1] = [0.9, 0.5, 0.4, 0.2]
    logits[0, 1, 79] = 0.0

    detections = detector.decode_boxes(decoder_outputs(boxes, logits), 640, 480)

    assert detections.dtype == np.float32
    assert detections.shape[1] == 6 and len(detections) <= 300
    sigmoid = 1 / (1 + np.exp(-np.array([2.0, 1.0, 0.0])))
    # Class index 11 is COCO category 13, after the gap at 12. Class index 79 is category 90.
    np.testing.assert_allclose(detections[0], [160, 180, 480, 300, sigmoid[0], 4], rtol=1e-6)
    np.testing.assert_allclose(detections[1], [160, 180, 480, 300, sigmoid[1], 13], rtol=1e-6)
    np.testing.assert_allclose(detections[2], [448, 192, 640, 288, sigmoid[2], 90], rtol=1e-6)
    assert (np.diff(detections[:, 4]) <= 0).all()
    assert (detections[:, 2] <= 640).all() and (detections[:, 3] <= 480).all()


def test_decode_keeps_the_best_300_pairs_and_drops_empty_boxes(load_script) -> None:
    detector = load_script("inference").DfineN
    rng = np.random.default_rng(3)
    boxes = rng.random((1, 300, 4), dtype=np.float32) * 0.5 + 0.25
    logits = rng.random((1, 300, 80), dtype=np.float32) * 10 - 5
    boxes[0, 5, 2:] = 0  # An empty box never scores.

    detections = detector.decode_boxes(decoder_outputs(boxes, logits), 100, 100)

    scores = (1 / (1 + np.exp(-logits[0]))).ravel()
    order = np.argsort(-scores, kind="stable")[:300]
    kept = order // 80 != 5
    assert len(detections) == np.count_nonzero(kept) < 300
    np.testing.assert_allclose(detections[:, 4], scores[order][kept], rtol=1e-6)
    assert (detections[:, 2] > detections[:, 0]).all() and (detections[:, 3] > detections[:, 1]).all()


def test_package_rejects_components_from_different_builds(load_script, tmp_path) -> None:
    detector = load_script("inference").DfineN
    with pytest.raises(ValueError, match="different builds"):
        detector._find_mpks(write_package(tmp_path / "package", MPKS[0], OTHER_DECODER))


def test_cli_prints_detections_with_buffers_sized_to_the_image(load_script, runtime, package, tmp_path, capsys):
    cv2 = pytest.importorskip("cv2")
    _, state = runtime
    inference = load_script("inference")
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), frame(800, 1400))

    assert inference.main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    options = state.options["backbone"].preprocess
    assert (options.input_max_width, options.input_max_height) == (1400, 800)
    decoder = state.options["decoder"]
    assert decoder.decode_type == runtime[0].BoxDecodeType.DetrFocal
    assert (decoder.num_classes, decoder.top_k, decoder.score_threshold) == (80, 300, 0.0)
    assert (decoder.boxdecode_original_width, decoder.boxdecode_original_height) == (65_536, 65_536)
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(line.startswith("class=") for line in lines)


# Mixed portrait, landscape and square images.
SHAPES = [(48, 64), (64, 48), (30, 90), (90, 30), (40, 40), (55, 70), (70, 55), (33, 77), (77, 33)]


def write_images(directory: Path, count: int) -> list[dict]:
    image_module = pytest.importorskip("PIL.Image")
    directory.mkdir()
    records = []
    for index in range(count):
        height, width = SHAPES[index % len(SHAPES)]
        name = f"{index}.png"
        image_module.fromarray(frame(height, width, index)).save(directory / name)
        records.append({"id": 100 + index, "file_name": name, "width": width, "height": height})
    return records


def test_queued_predictions_match_infer_in_dataset_order(load_script, runtime, package, tmp_path) -> None:
    accuracy = load_script("accuracy")
    detector = load_script("inference").DfineN
    image_dir = tmp_path / "val2017"
    # More images than the queue holds, ending with a partial queue and including the square image without detections.
    records = write_images(image_dir, 9)

    with detector(package, max_frame_width=90, max_frame_height=90) as model:
        detections, _ = accuracy.predict(model, image_dir, records)
    with detector(package, max_frame_width=90, max_frame_height=90) as model:
        images = [accuracy.read_rgb(image_dir / record["file_name"], record) for record in records]
        expected = [accuracy.coco_rows(model.infer(image), record["id"]) for record, image in zip(records, images)]

    np.testing.assert_array_equal(detections, np.concatenate(expected), strict=True)
    image_ids = list(dict.fromkeys(int(image_id) for image_id in detections[:, 0]))
    assert image_ids == [record["id"] for record in records if (record["height"], record["width"]) != (40, 40)]


def test_accuracy_scores_class_predictions_with_coco_ids(load_script, runtime, monkeypatch, tmp_path) -> None:
    accuracy = load_script("accuracy")
    _, state = runtime
    image_dir = tmp_path / "val2017"
    # The fifth, square image gets no detections.
    records = write_images(image_dir, 5)
    truth = MagicMock()
    truth.getImgIds.return_value = [record["id"] for record in records]
    truth.loadImgs.return_value = records
    truth.getCatIds.return_value = list(reversed(COCO_CATEGORY_IDS))
    monkeypatch.setattr(accuracy, "COCO", lambda path: truth)
    monkeypatch.setattr(accuracy, "COCOeval_faster", MagicMock())
    monkeypatch.setattr(accuracy, "coco_stats", lambda scorer, metrics, max_dets: {"coco_map": 0.5})
    package = write_package(tmp_path / "package", *MPKS)
    args = ["--mpk", f"backbone={package / MPKS[0]}", "--mpk", f"decoder={package / MPKS[1]}"]
    args += ["--dataset", f"coco-2017-val={tmp_path}", "--output", str(tmp_path)]

    assert accuracy.main(args) == 0

    report = json.loads((tmp_path / "model-report.json").read_text())["datasets"]["coco-2017-val"]
    assert (report["evaluated_samples"], report["available_samples"]) == (5, 5)
    # The backbone's buffers fit the largest sampled image.
    options = state.options["backbone"].preprocess
    assert (options.input_max_width, options.input_max_height) == (90, 90)
    rows = truth.loadRes.call_args.args[0]
    assert set(rows[:, 6]) <= set(COCO_CATEGORY_IDS) and 6 not in rows[:, 6]
    assert set(rows[:, 0]) == {100, 101, 102, 103}
    # The image without detections stays in the scored population.
    assert accuracy.COCOeval_faster.return_value.params.imgIds == [100, 101, 102, 103, 104]
    assert (rows[:, 3] > 0).all() and (rows[:, 4] > 0).all()


def test_accuracy_reads_original_rgb(load_script, tmp_path) -> None:
    image_module = pytest.importorskip("PIL.Image")
    accuracy = load_script("accuracy")
    path = tmp_path / "image.png"
    pixels = frame(20, 30)
    image_module.fromarray(pixels).save(path)

    np.testing.assert_array_equal(accuracy.read_rgb(path, {"width": 30, "height": 20}), pixels, strict=True)


def test_accuracy_helpers_load_without_pyneat(load_script, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "pyneat", None)
    accuracy: ModuleType = load_script("accuracy")
    rows = accuracy.coco_rows(np.float32([[1, 2, 4, 8, 0.5, 90]]), 7)
    np.testing.assert_array_equal(rows, [[7, 1, 2, 3, 6, 0.5, 90]])


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["coco-2017-val"]["evaluated_samples"] == 5000
