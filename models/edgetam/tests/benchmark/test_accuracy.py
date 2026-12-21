"""Checks of EdgeTAM's standalone tracker, its DAVIS scoring, and a measured accuracy report."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

COMPONENTS = ("image_encoder", "memory_attention", "mask_decoder", "memory_encoder")
BUILD = "edgetam_w16a16_w8a16_w16a16_w8a8"
FRAME = (48, 64)


class _Tensor:
    """A Neat tensor holding one array."""

    def __init__(self, array: np.ndarray):
        self.array = np.asarray(array)

    def to_numpy(self, copy: bool) -> np.ndarray:
        return self.array.copy() if copy else self.array


class _Runner:
    """A component runner that records its calls and returns fixed outputs, reusing their buffers."""

    def __init__(self, component: str, outputs: list[np.ndarray], calls: list[tuple[str, list[np.ndarray]]]):
        self.component, self.outputs, self.calls = component, [_Tensor(array) for array in outputs], calls

    def run(self, inputs: list[Any], timeout_ms: int) -> list[_Tensor]:
        self.calls.append((self.component, [getattr(item, "array", item) for item in inputs]))
        return self.outputs

    def close(self) -> None:
        pass


def _decoder_outputs(object_score: float = 1.0) -> list[np.ndarray]:
    """Mask decoder outputs whose best tracked mask is mask 2: logits 2 on the left half, -2 on the right."""
    masks = np.full((1, 256, 256, 4), -2, np.float32)
    masks[0, :, :128, 2] = 2
    masks[0, :, :, 0] = 5
    pointers = np.arange(4, dtype=np.float32)[None, :, None].repeat(256, axis=2)
    return [masks, np.array([[0.9, 0.1, 0.8, 0.3]], np.float32), np.full((1, 1), object_score, np.float32), pointers]


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A pyneat stand-in whose four models build recording runners."""
    pyneat = MagicMock()
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    calls: list[tuple[str, list[np.ndarray]]] = []
    outputs = {
        "image_encoder": [np.zeros(1), np.zeros(2), np.zeros(3)],
        "memory_attention": [np.ones(1)],
        "mask_decoder": _decoder_outputs(),
        "memory_encoder": [np.ones((1, 512, 64), np.float32)],
    }
    models = {}
    for component in COMPONENTS:
        model = MagicMock()
        model.build.side_effect = lambda inputs, component=component, **options: _Runner(
            component, outputs[component], calls
        )
        models[component] = model
    pyneat.Model.side_effect = lambda path, options: models[
        next(name for name in COMPONENTS if path.endswith(f"_{name}_mpk.tar.gz"))
    ]
    pyneat.ModelOptions.side_effect = MagicMock

    def from_numpy(array, **options):
        assert all(stride > 0 for stride in array.strides)
        return _Tensor(np.array(array))

    pyneat.Tensor.from_numpy.side_effect = from_numpy
    return {"pyneat": pyneat, "calls": calls, "outputs": outputs}


def write_package(directory: Path, *names: str) -> Path:
    """An extracted package folder holding empty MPKs with these names."""
    directory.mkdir(exist_ok=True)
    for name in names:
        (directory / name).touch()
    return directory


MPKS = tuple(f"{BUILD}_{component}_mpk.tar.gz" for component in COMPONENTS)


@pytest.fixture
def package(tmp_path: Path) -> Path:
    return write_package(tmp_path / "package", *MPKS)


@pytest.fixture
def inference(load_script: Callable[[str], ModuleType], runtime: dict[str, Any]) -> ModuleType:
    pytest.importorskip("cv2")
    return load_script("inference")


def _frame(value: int = 0) -> np.ndarray:
    return np.full((*FRAME, 3), value, np.uint8)


def _components(calls: list[tuple[str, list[np.ndarray]]]) -> list[str]:
    return [component for component, _ in calls]


def test_package_components_must_come_from_one_build(inference: ModuleType, tmp_path: Path) -> None:
    # A memory encoder from another build would write memories the other three components cannot read.
    package = write_package(tmp_path / "package", *MPKS[:3], "edgetam_w8a8_memory_encoder_mpk.tar.gz")

    with pytest.raises(ValueError, match="different builds"):
        inference.Edgetam._find_mpks(package)


def test_a_click_prompts_the_first_frame_and_later_frames_attend_to_the_bank(
    inference: ModuleType, runtime: dict[str, Any], package: Path
) -> None:
    calls = runtime["calls"]
    with inference.Edgetam(package) as model:
        state = model.new_state()
        first = model.infer(_frame(), state, click=(16, 24))
        prompted = list(calls)
        second = model.infer(_frame(), state)
        runtime["outputs"]["mask_decoder"][0].fill(-9)

    assert _components(prompted) == ["image_encoder", "mask_decoder", "memory_encoder"]
    assert _components(calls[3:]) == list(COMPONENTS)
    # The click is scaled from the 64x48 frame to 1024x1024 model pixels, then shifted to the pixel centre.
    coords, types = dict(prompted)["mask_decoder"][-2:]
    np.testing.assert_allclose(coords[0, 0, 0], (np.array([256, 512]) + 0.5) / 512 - 1)
    assert types[0, 0].argmax(axis=-1).tolist() == [2, 0, 0]
    # The prompted frame's memory takes the thresholded mask, a tracked frame's its probabilities.
    prompted_memory = dict(prompted)["memory_encoder"][1]
    assert set(np.unique(prompted_memory)) == {0.0, 1.0}
    tracked_memory = calls[-1][1][1]
    assert tracked_memory.shape == (1, 1024, 1024, 1) and 0.5 < tracked_memory[0, 0, 0, 0] < 1
    # Both frames keep mask 2, the best of masks 1-3, resized to the frame and owned by the caller.
    for result in (first, second):
        assert result.shape == (1, *FRAME) and result.dtype == np.float32
        assert (result[0, :, :28] > 0).all() and (result[0, :, 36:] < 0).all()
    assert len(state.objects) == 1 and len(state.objects[0].memories) == 1
    memories, used_memories, pointers, used_pointers = calls[4][1][1:]
    assert used_memories.tolist() == [[1, 0, 0, 0, 0, 0, 0]] and used_pointers[0, :2].tolist() == [1, 0]
    assert pointers[0, 0, 0] == 2


def test_a_box_keeps_mask_zero_and_pointer_zero_when_the_mask_is_stable(
    inference: ModuleType, runtime: dict[str, Any], package: Path
) -> None:
    with inference.Edgetam(package) as model:
        result = model.infer(_frame(), model.new_state(), box=(8, 6, 40, 30))

    coords, types = dict(runtime["calls"])["mask_decoder"][-2:]
    np.testing.assert_allclose(coords[0, 0, :2], (np.array([[128, 128], [640, 640]]) + 0.5) / 512 - 1)
    assert types[0, 0].argmax(axis=-1).tolist() == [3, 4, 0]
    assert (result == 5).all()


def test_masks_seed_each_objects_memory_and_share_one_encoding_per_frame(
    inference: ModuleType, runtime: dict[str, Any], package: Path
) -> None:
    masks = np.zeros((2, *FRAME), bool)
    masks[0, :24, :32] = True
    masks[1, 24:, 32:] = True

    with inference.Edgetam(package) as model:
        state = model.new_state()
        first = model.infer(_frame(), state, mask=masks)
        tracked = model.infer(_frame(), state)

    calls = runtime["calls"]
    assert _components(calls).count("image_encoder") == 2
    assert _components(calls[:5]) == ["image_encoder", "mask_decoder", "memory_encoder"] * 1 + [
        "mask_decoder",
        "memory_encoder",
    ]
    # Each memory starts from the object's mask at 1024x1024, and its pointer from its box's decoder run.
    seeded = [inputs[1][0, ..., 0] for component, inputs in calls[:5] if component == "memory_encoder"]
    assert seeded[0][:500, :500].all() and not seeded[0][524:].any() and seeded[1][524:, 524:].all()
    first_box = [inputs[-2] for component, inputs in calls[:5] if component == "mask_decoder"][0]
    np.testing.assert_allclose(first_box[0, 0, :2], (np.array([[0, 0], [512, 512]]) + 0.5) / 512 - 1)
    assert [memory.first_pointer[0] for memory in state.objects] == [0, 0]
    np.testing.assert_array_equal(first > 0, masks)
    assert tracked.shape == (2, *FRAME)


def test_track_prompts_only_the_first_frame_of_a_fresh_state(
    inference: ModuleType, runtime: dict[str, Any], package: Path
) -> None:
    frames = [_frame(value) for value in range(3)]

    with inference.Edgetam(package) as model:
        stopped = model.track(frames, click=(10, 10))
        next(stopped)
        stopped.close()
        tracked = list(model.track(frames, click=(10, 10)))
        state = model.new_state()
        inferred = [model.infer(frames[0], state, click=(10, 10)), *(model.infer(frame, state) for frame in frames[1:])]

    assert len(tracked) == 3
    for expected, actual in zip(inferred, tracked, strict=True):
        np.testing.assert_array_equal(expected, actual)
    # The early stop prompted once; each full video prompts once and tracks two frames.
    assert _components(runtime["calls"]).count("memory_attention") == 4


def test_a_started_state_takes_no_second_prompt(inference: ModuleType, package: Path) -> None:
    with inference.Edgetam(package) as model:
        state = model.new_state()
        model.infer(_frame(), state, click=(1, 1))

        with pytest.raises(ValueError, match="only the first frame"):
            model.infer(_frame(), state, click=(1, 1))


def test_an_absent_object_gets_the_no_object_logits(
    inference: ModuleType, runtime: dict[str, Any], package: Path
) -> None:
    runtime["outputs"]["mask_decoder"][2] = np.zeros((1, 1), np.float32)

    with inference.Edgetam(package) as model:
        result = model.infer(_frame(), model.new_state(), click=(1, 1))

    assert (result == inference.Edgetam.NO_OBJECT_LOGIT).all()


def test_cli_tracks_the_frames_in_order_and_saves_one_mask_per_frame(
    inference: ModuleType, runtime: dict[str, Any], package: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    cv2 = pytest.importorskip("cv2")
    frames = []
    for index in range(3):
        frames.append(tmp_path / f"{index:05d}.jpg")
        assert cv2.imwrite(str(frames[-1]), np.full((*FRAME, 3), 100, np.uint8))
    output = tmp_path / "masks"

    args = ["--model-package-dir", str(package), "--input", *map(str, frames), "--box", "8", "6", "40", "30"]
    assert inference.main([*args, "--output", str(output)]) == 0

    image = runtime["pyneat"].Model.call_args_list[0].args[1].preprocess
    assert (image.input_max_width, image.input_max_height) == (64, 48)
    assert capsys.readouterr().out.splitlines() == [
        f"frame 0: {FRAME[0] * FRAME[1]} object pixels",
        "frame 1: 1536 object pixels",
        "frame 2: 1536 object pixels",
    ]
    saved = [cv2.imread(str(output / f"{index:05d}.png"), cv2.IMREAD_GRAYSCALE) for index in range(3)]
    assert [int((mask > 0).sum()) for mask in saved] == [3072, 1536, 1536]


@pytest.fixture
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    pytest.importorskip("cv2")
    pytest.importorskip("PIL")
    return load_script("accuracy")


def _square(top: int, left: int, side: int, shape: tuple[int, int] = (480, 854)) -> np.ndarray:
    mask = np.zeros(shape, bool)
    mask[top : top + side, left : left + side] = True
    return mask


def test_the_highest_logit_wins_an_overlap_and_no_positive_logit_is_background(script: ModuleType) -> None:
    logits = np.full((2, 480, 854), -5, np.float32)
    logits[0, :, :400] = 5
    logits[1, 240:] = 3

    labels = script.label_map(logits, np.array([1, 7], np.uint8))

    assert labels.shape == (480, 854)
    assert (labels[:, :400] == 1).all() and (labels[240:, 400:] == 7).all() and not labels[:240, 400:].any()


def _write_sequence(dataset: Path, sequence: str, frames: int) -> np.ndarray:
    """Write a DAVIS sequence whose frame k is filled with k, every frame annotated with objects 2 and 5."""
    import cv2
    from PIL import Image

    truth = np.zeros((48, 64), np.uint8)
    truth[:24] = 2
    truth[24:, :32] = 5
    (dataset / "val" / sequence).mkdir(parents=True)
    (dataset / "annotations" / sequence).mkdir(parents=True)
    for index in range(frames):
        assert cv2.imwrite(str(dataset / f"val/{sequence}/{index:05d}.jpg"), np.full((48, 64, 3), index, np.uint8))
        Image.fromarray(truth).save(dataset / f"annotations/{sequence}/{index:05d}.png")
    return truth


def test_a_sequence_prompts_each_annotated_object_with_its_mask_and_scores_the_middle_frames(
    script: ModuleType, tmp_path: Path
) -> None:
    truth = _write_sequence(tmp_path, "seq", 4)
    model = MagicMock()
    perfect = np.stack([np.where(truth == object_id, 1.0, -1.0) for object_id in (2, 5)]).astype(np.float32)
    model.infer.return_value = perfect

    scores = script.score_sequence(model, tmp_path, "seq")

    first_call, *tracked = model.infer.call_args_list
    np.testing.assert_array_equal(first_call.kwargs["mask"], perfect > 0)
    assert first_call.args[1] is model.new_state.return_value
    assert [call.args[0][0, 0, 0] for call in tracked] == [1, 2, 3] and all(not call.kwargs for call in tracked)
    assert scores == {2: (1.0, 1.0), 5: (1.0, 1.0)}


def test_each_sequence_starts_from_a_fresh_prompted_state(script: ModuleType, tmp_path: Path) -> None:
    _write_sequence(tmp_path, "first", 3)
    _write_sequence(tmp_path, "second", 3)
    model = MagicMock()
    states = [object(), object()]
    model.new_state.side_effect = states
    model.infer.return_value = np.full((2, 48, 64), -1.0, np.float32)

    script.score_sequence(model, tmp_path, "first")
    script.score_sequence(model, tmp_path, "second")

    calls = model.infer.call_args_list
    assert [call.args[1] for call in calls] == [states[0]] * 3 + [states[1]] * 3
    assert ["mask" in call.kwargs for call in calls] == [True, False, False] * 2
    assert [call.args[0][0, 0, 0] for call in calls] == [0, 1, 2] * 2


def test_scores_follow_the_davis_evaluation(script: ModuleType) -> None:
    truth, empty = _square(100, 100, 200), np.zeros((480, 854), bool)

    assert script.region_overlap(truth, truth) == script.boundary_f_measure(truth, truth) == 1.0
    assert script.region_overlap(empty, empty) == script.boundary_f_measure(empty, empty) == 1.0
    assert script.region_overlap(empty, truth) == script.boundary_f_measure(empty, truth) == 0.0
    assert script.region_overlap(_square(100, 200, 200), truth) == pytest.approx(1 / 3)
    # Boundaries 5 pixels apart match within the 8-pixel tolerance of a 480x854 frame; 50 pixels apart they do not.
    assert script.boundary_f_measure(_square(105, 105, 200), truth) == pytest.approx(1.0, abs=0.02)
    assert script.boundary_f_measure(_square(150, 150, 200), truth) < 0.3


def test_the_boundary_is_one_pixel_wide(script: ModuleType) -> None:
    edges = script.boundary(_square(2, 2, 4, (8, 8)))

    assert edges.sum() == 16 and not edges[3:5, 3:5].any()


def test_metrics_average_over_the_objects_of_every_sequence(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Three objects in two sequences: each object weighs the same, not each sequence.
    scores = {"bear": {1: (0.9, 0.6), 2: (0.6, 0.3)}, "camel": {1: (0.3, 0.0)}}
    monkeypatch.setattr(script, "score_sequence", lambda model, dataset, sequence: scores[sequence])

    metrics = script.evaluate(script.score_sequences(object(), tmp_path, ["bear", "camel"]))

    assert metrics == pytest.approx({"jf_mean": 0.45, "j_mean": 0.6, "f_mean": 0.3})


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
    assert accuracy["datasets"]["davis-2017-val"]["evaluated_samples"] == 30
