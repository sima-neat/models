"""Host checks of RT-DETRv2 R50vd-m's inference class, CLI and queued accuracy loop. The board measures accuracy."""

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

MPKS = ("rt_detr_v2_r50vd_m_w16a16_backbone_mpk.tar.gz", "rt_detr_v2_r50vd_m_w16a16_decoder_mpk.tar.gz")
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
    """A PyNeat tensor stand-in that hands out its array."""

    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def to_numpy(self, copy: bool = True) -> np.ndarray:
        return self.array.copy() if copy else self.array


def copy_array(array: np.ndarray, **_: object) -> FakeTensor:
    """Copy an array as PyNeat does, which fails on a read-only one and on an axis added with [None]."""
    if not array.flags.writeable or 0 in array.strides:
        raise RuntimeError("transfer: standard DMA-BUF payload copy failed")
    return FakeTensor(np.array(array))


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
    """NHWC feature maps, proposal scores with ties, and box offsets that depend on the frame's pixels and size."""
    frame = inputs[0].array
    rng = np.random.default_rng([int(frame.sum()), *frame.shape])
    maps = [rng.normal(size=(1, side, side, 256)).astype(np.float32) for side in (80, 40, 20)]
    scores = rng.normal(size=(1, 8400)).astype(np.float32)
    scores[0, rng.choice(8400, 40, replace=False)] = scores.max()
    offsets = rng.normal(size=(1, 8400, 4)).astype(np.float32)
    # A square frame finds nothing: every box has no width.
    offsets[..., 2] -= 60 * (frame.shape[0] == frame.shape[1])
    return [FakeTensor(array) for array in (*maps, scores, offsets)]


def fake_decoder(inputs: list[FakeTensor]) -> list[FakeTensor]:
    """Box references from the selected proposals, and logits from the selected features and a feature map."""
    *maps, selected, references = (tensor.array for tensor in inputs)
    assert [feature_map.shape for feature_map in maps] == [(1, side, side, 256) for side in (80, 40, 20)]
    assert selected.shape == (1, 300, 256) and references.shape == (1, 300, 4)
    offsets = np.zeros((1, 300, 4), np.float32)
    # The frame finds nothing when its proposals have no width. Border cells ignore their offset, so they never show it.
    offsets[..., 2] = -60 if (references[..., 2] < -10).any() else 0
    rng = np.random.default_rng(selected.view(np.uint32).ravel()[:64])
    logits = (rng.normal(-4, 3, size=(1, 300, 80)) + maps[0][0, 0, 0, 0]).astype(np.float32)
    logits[0, :, 5] = -20  # Category ID 6 never ranks among the 300 best pairs.
    return [FakeTensor(references.copy()), FakeTensor(offsets), FakeTensor(logits)]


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


@pytest.fixture
def runtime(monkeypatch):
    """pyneat with fake tensors and input-dependent runners that check a backbone output buffer is free."""
    pyneat = MagicMock(__version__="test")
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    pyneat.Tensor.from_numpy.side_effect = copy_array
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


def test_decoder_reads_the_feature_maps_in_place(load_script, runtime) -> None:
    detector = load_script("inference").RtDetrV2R50vdM
    outputs = fake_backbone([FakeTensor(frame(30, 50))])

    *maps, selected, references = detector.decoder_inputs(outputs)

    assert all(feature_map is output for feature_map, output in zip(maps, outputs[:3], strict=True))
    expected = detector.select_queries(*[[tensor.array for tensor in outputs[:3]], outputs[3].array, outputs[4].array])
    np.testing.assert_array_equal(selected.array, expected[0])
    np.testing.assert_array_equal(references.array, expected[1])


def logit(probability: float) -> np.ndarray:
    return np.log(probability) - np.log1p(-np.asarray(probability))


def test_decoding_ranks_query_class_pairs_scales_and_clips_boxes_and_maps_category_ids(load_script) -> None:
    detector = load_script("inference").RtDetrV2R50vdM
    references = np.zeros((1, 300, 4), np.float32)
    offsets = np.zeros((1, 300, 4), np.float32)
    logits = np.full((1, 300, 80), -20, np.float32)
    # Query 0 is a centered box with two confident classes. Query 1 crosses the right edge. Query 2 is empty.
    references[0, 0], offsets[0, 0] = logit([0.5, 0.5, 0.5, 0.25]) - 1, 1
    references[0, 1] = logit([0.9, 0.5, 0.4, 0.2])
    offsets[0, 2, 2:] = -60
    logits[0, 0, [3, 11]] = [2, 1]
    logits[0, 1, 79] = 0
    logits[0, 2, 0] = 3

    detections = detector.decode_boxes(references, offsets, logits, 640, 480)

    scores = 1 / (1 + np.exp(-np.array([2, 1, 0])))
    assert detections.dtype == np.float32
    # Class index 11 is COCO category 13, after the gap at 12. Class index 79 is category 90.
    np.testing.assert_allclose(detections[0], [160, 180, 480, 300, scores[0], 4], rtol=1e-5)
    np.testing.assert_allclose(detections[1], [160, 180, 480, 300, scores[1], 13], rtol=1e-5)
    np.testing.assert_allclose(detections[2], [448, 192, 640, 288, scores[2], 90], rtol=1e-5)
    # All 80 pairs of the empty box rank among the 300 best, by their query's index, and are dropped.
    assert len(detections) == 220


@pytest.mark.parametrize("name", ["references", "offsets", "logits"])
def test_decoding_rejects_non_finite_outputs(load_script, name) -> None:
    detector = load_script("inference").RtDetrV2R50vdM
    outputs = {"references": (1, 300, 4), "offsets": (1, 300, 4), "logits": (1, 300, 80)}
    outputs = {key: np.zeros(shape, np.float32) for key, shape in outputs.items()}
    outputs[name][0, 7, 1] = np.nan

    with pytest.raises(ValueError, match=f"non-finite decoder {name}"):
        detector.decode_boxes(**outputs, width=640, height=480)


def test_cli_prints_detections_with_buffers_sized_to_the_image(load_script, runtime, package, tmp_path, capsys):
    cv2 = pytest.importorskip("cv2")
    _, state = runtime
    inference = load_script("inference")
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), frame(800, 1400))

    assert inference.main(["--model-package-dir", str(package), "--input", str(image)]) == 0

    options = state.options["backbone"].preprocess
    assert (options.input_max_width, options.input_max_height) == (1400, 800)
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(line.startswith("class=") for line in lines)


@pytest.mark.parametrize("limit", [{"max_frame_width": 4097}, {"max_frame_height": 0}])
def test_a_frame_limit_neat_cannot_resize_is_rejected(load_script, runtime, package, limit) -> None:
    with pytest.raises(ValueError, match=f"{next(iter(limit))} must be from 1 to 4096"):
        load_script("inference").RtDetrV2R50vdM(package, **limit)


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
    detector = load_script("inference").RtDetrV2R50vdM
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
