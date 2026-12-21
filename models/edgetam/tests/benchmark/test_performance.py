"""Checks of EdgeTAM's benchmark flow and its tracker's CPU steps against the calibration tracker, and of a measured
performance report."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from queue import Queue
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

COMPONENTS = ["image_encoder", "memory_attention", "mask_decoder", "memory_encoder"]


@pytest.fixture
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    pytest.importorskip("cv2")
    return load_script("performance")


@pytest.fixture
def model(script: ModuleType) -> type:
    return script.Edgetam


@pytest.fixture
def calibration(load_script: Callable[[str], ModuleType]) -> ModuleType:
    pytest.importorskip("PIL")
    pytest.importorskip("onnx")
    return load_script("calibration")


def _channels_last(value: np.ndarray) -> np.ndarray:
    return value.transpose(0, 2, 3, 1) if value.ndim == 4 else value


def _decoded(seed: int, object_score: float = 1.0, stable: bool = True) -> dict[str, np.ndarray]:
    """Seeded mask decoder outputs, channels first as the graphs give them."""
    rng = np.random.default_rng(seed)
    masks = rng.normal(size=(1, 4, 256, 256)).astype(np.float32)
    if stable:
        masks[0, 0] = np.where(masks[0, 0] > 0, 3, -3)
    return {
        "mask_logits": masks,
        "iou_scores": rng.uniform(size=(1, 4)).astype(np.float32),
        "object_score_logits": np.full((1, 1), object_score, np.float32),
        "object_pointers": rng.normal(size=(1, 4, 256)).astype(np.float32),
    }


def test_the_tracker_reads_the_graphs_interfaces(model: type, load_script: Callable[[str], ModuleType]) -> None:
    pytest.importorskip("onnx")
    surgery = load_script("surgery")
    interfaces = surgery.INTERFACES

    def shape(component: str, direction: str, name: str) -> tuple[int, ...]:
        return _channels_last(np.zeros(interfaces[component][direction][name])).shape

    assert list(model.COMPONENTS) == surgery.COMPONENTS == COMPONENTS
    assert shape("mask_decoder", "outputs", "mask_logits") == (1, model.MASK_SIZE, model.MASK_SIZE, model.MASKS)
    assert shape("mask_decoder", "outputs", "object_pointers") == (1, model.MASKS, model.HIDDEN)
    assert shape("memory_encoder", "inputs", "mask") == (1, model.IMAGE_SIZE, model.IMAGE_SIZE, 1)
    assert shape("memory_encoder", "outputs", "memory") == (1, model.MEMORY_TOKENS, model.MEMORY_DIM)
    names = ["memories", "memory_mask", "object_pointers", "object_pointer_mask"]
    bank = _bank(load_script, np.zeros((model.MEMORY_TOKENS, model.MEMORY_DIM)), np.zeros(model.HIDDEN))
    assert [array.shape for array in bank.arrays()] == [
        tuple(interfaces["memory_attention"]["inputs"][name]) for name in names
    ]
    assert list(model.POINT_TYPES) == surgery.POINT_TYPES and model.PROMPT_POINTS == surgery.PROMPT_POINTS


def _bank(load_script: Callable[[str], ModuleType], memory: np.ndarray, pointer: np.ndarray) -> Any:
    return load_script("inference")._ObjectMemory(np.asarray(memory, np.float32), np.asarray(pointer, np.float32))


def test_prompts_match_the_calibration_trackers(model: type, calibration: ModuleType) -> None:
    point = (546.1, 568.9)
    click = calibration.Prompt(points=(point,), types=("foreground",)).inputs()
    box = calibration.Prompt(points=((10, 20), (300, 400)), types=("box_top_left", "box_bottom_right")).inputs()

    prompts = [
        (model.prompt_arrays([point], ["foreground"]), click),
        (model.prompt_arrays([(10, 20), (300, 400)], ["box_top_left", "box_bottom_right"]), box),
        (model.prompt_arrays([], []), calibration.NO_PROMPT.inputs()),
    ]

    for (coords, types), expected in prompts:
        np.testing.assert_allclose(coords, _channels_last(expected["point_coords"]), atol=1e-6)
        np.testing.assert_array_equal(types, _channels_last(expected["point_types"]))


# One point or none picks among masks 1-3; more points keep mask 0. A negative object score hides the object.
@pytest.mark.parametrize("points", [1, 2])
@pytest.mark.parametrize("stable", [True, False])
@pytest.mark.parametrize("object_score", [1.0, -3.0])
def test_the_mask_choice_matches_the_calibration_trackers(
    model: type, calibration: ModuleType, points: int, stable: bool, object_score: float
) -> None:
    decoded = _decoded(seed=3, object_score=object_score, stable=stable)
    expected_mask, expected_pointer = calibration.select_mask(decoded, multimask=points <= 1)

    mask, pointer = model.choose_mask(
        _channels_last(decoded["mask_logits"])[0],
        decoded["iou_scores"][0],
        object_score,
        decoded["object_pointers"][0],
        points=points,
    )

    np.testing.assert_array_equal(mask, expected_mask)
    np.testing.assert_array_equal(pointer, expected_pointer)


def test_the_memory_bank_matches_the_calibration_trackers(
    calibration: ModuleType, load_script: Callable[[str], ModuleType]
) -> None:
    rng = np.random.default_rng(7)
    reference, bank = calibration.Tracker(sessions={}), None
    for frame in range(20):
        memory = rng.normal(size=(512, 64)).astype(np.float32)
        pointer = rng.normal(size=256).astype(np.float32)
        reference.memories.append(memory[None])
        reference.pointers.append(pointer)
        if bank is None:
            bank = _bank(load_script, memory, pointer)
        else:
            bank.add(memory, pointer)
        # Checked while the bank fills and once the oldest tracked frames have left it.
        if frame in (0, 3, 19):
            for array, expected in zip(bank.arrays(), reference.bank().values(), strict=True):
                np.testing.assert_array_equal(array, expected)


def test_the_tracked_memory_mask_takes_the_sigmoid_of_the_upsampled_logits(
    model: type, calibration: ModuleType
) -> None:
    pytest.importorskip("torch")
    mask = np.random.default_rng(5).normal(scale=4, size=(256, 256)).astype(np.float32)
    instance = model.__new__(model)
    instance._mask_threads = None

    tracked = instance._probabilities(mask.copy())

    np.testing.assert_allclose(tracked, _channels_last(calibration.sigmoid(calibration.upsample(mask))), atol=1e-4)


def test_a_frame_without_the_object_remembers_an_empty_mask(model: type) -> None:
    instance = model.__new__(model)
    instance._mask_threads = None

    absent = instance._probabilities(np.full((256, 256), model.NO_OBJECT_LOGIT, np.float32))

    assert absent.shape == (1, 1024, 1024, 1) and not absent.any()


def test_the_frame_is_a_seeded_sequences_first_frame_and_the_click_lands_inside_its_object(
    script: ModuleType, tmp_path: Path
) -> None:
    cv2 = pytest.importorskip("cv2")
    for sequence in ("bear", "camel"):
        for frame in ("00000", "00001"):
            (tmp_path / "val" / sequence).mkdir(parents=True, exist_ok=True)
            (tmp_path / "annotations" / sequence).mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(tmp_path / "val" / sequence / f"{frame}.jpg"), np.full((480, 640, 3), 200, np.uint8))
            objects = np.zeros((480, 640), np.uint8)
            # A thin object and a 100x100 object that touches the image's left edge.
            objects[10:14, 300:600] = 38
            objects[200:300, 0:100] = 75
            assert cv2.imwrite(str(tmp_path / "annotations" / sequence / f"{frame}.png"), objects)
    (tmp_path / "val.txt").write_text("bear\ncamel\n", encoding="utf-8")

    image = script.sample_image(tmp_path, script.SPLIT)
    x, y = script.object_click(image)
    loaded, frame = script.load_inputs(tmp_path)

    assert image == script.sample_image(tmp_path, script.SPLIT) == loaded and image.name == "00000.jpg"
    assert frame.shape == (720, 1280, 3)
    # A 640x480 image fills 960x720 of the frame, 160 columns in: the click is the square's centre, scaled by 1.5.
    assert (x, y) == pytest.approx((160 + 50 * 1.5, 250 * 1.5), abs=2)


def _run_main(script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_class: MagicMock) -> None:
    monkeypatch.setattr(script, "Edgetam", model_class)
    monkeypatch.setattr(script, "load_inputs", lambda dataset: (dataset / "val/bear/00000.jpg", "frame"))
    monkeypatch.setattr(script, "object_click", lambda image: (5.0, 6.0))
    args = ["--dataset", f"davis-2017-val={tmp_path}", "--output", str(tmp_path)]
    for role in COMPONENTS:
        mpk = tmp_path / f"edgetam_w16a16_w8a16_w16a16_w8a8_{role}_mpk.tar.gz"
        mpk.touch()
        args += ["--mpk", f"{role}={mpk}"]
    script.main(args)


def test_the_click_and_one_tracked_frame_run_on_the_timed_frame_before_timing(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_class = MagicMock()
    # Like Edgetam, the model is its own context.
    model = model_class.return_value
    model.__enter__.return_value = model
    monkeypatch.setattr(script, "pyneat", MagicMock())
    events: list[str] = []

    def check_latency(tracker, state, encoder, frame):
        assert model.infer.call_args_list == [
            call("frame", model.new_state.return_value, click=(5.0, 6.0)),
            call("frame", model.new_state.return_value),
        ]
        assert (tracker, state) == (model, model.new_state.return_value)
        assert encoder is model_class.return_value.image_encoder.build.return_value
        assert frame is model_class.frame_tensor.return_value
        events.append("latency")
        return [0.1], {"image_encoder": 50.0, "tracking": 50.0}

    def check_component(name, component, frame=None):
        assert component is getattr(model_class.return_value, name)
        assert (frame is model_class.frame_tensor.return_value) == (name == "image_encoder")
        events.append(name)

    monkeypatch.setattr(script, "measure_latency", check_latency)
    monkeypatch.setattr(
        script, "measure_throughput", MagicMock(return_value=MagicMock(fps=9.0, frames=1000, seconds=60.0))
    )
    monkeypatch.setattr(script, "measure_component", check_component)
    monkeypatch.setattr(script, "save_report", MagicMock())

    _run_main(script, monkeypatch, tmp_path, model_class)

    # The selected MPKs are the package, which stays in place through every measurement.
    model_class.assert_called_once_with(tmp_path.absolute())
    model_class.frame_tensor.assert_called_once_with("frame")
    build = model_class.return_value.image_encoder.build
    assert build.call_args.args == ([model_class.frame_tensor.return_value],)
    assert events == ["latency", *COMPONENTS]
    (output, *_) = script.save_report.call_args.args
    assert output == tmp_path
    assert "davis-2017-val bear/00000.jpg" in script.save_report.call_args.kwargs["workload"]


def test_a_failed_prediction_stops_before_timing(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_class = MagicMock()
    model_class.return_value.__enter__.return_value.infer.side_effect = RuntimeError("mask_decoder timed out")
    monkeypatch.setattr(script, "benchmark", MagicMock())

    with pytest.raises(RuntimeError, match="mask_decoder timed out"):
        _run_main(script, monkeypatch, tmp_path, model_class)

    model_class.return_value.__exit__.assert_called_once()
    script.benchmark.assert_not_called()


def test_the_timed_passes_track_each_encoded_frame_in_order(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "WARMUP_FRAMES", 2)
    monkeypatch.setattr(script, "MEASURED_FRAMES", 3)
    monkeypatch.setattr(script, "MIN_DURATION_S", 0)
    model, state, encoder = MagicMock(), object(), MagicMock()
    encoder.run.side_effect = lambda inputs, timeout_ms: [f"encoded {len(encoder.run.call_args_list)}"]
    model.segment.side_effect = lambda encoded, state: f"logits of {encoded[0]}"

    latencies, steps_ms = script.measure_latency(model, state, encoder, "frame")

    assert len(latencies) == 3 and set(steps_ms) == {"image_encoder", "tracking"}
    # Every frame ends with its mask at the frame's size, before the next frame starts.
    frames = [
        step
        for n in range(1, 6)
        for step in (call.segment([f"encoded {n}"], state), call.restore_masks(f"logits of encoded {n}", 1280, 720))
    ]
    assert model.mock_calls == frames


def test_the_throughput_pass_restores_every_tracked_mask(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(script, "WARMUP_FRAMES", 2)
    monkeypatch.setattr(script, "MEASURED_FRAMES", 3)
    monkeypatch.setattr(script, "MIN_DURATION_S", 0)
    monkeypatch.setattr(script, "pyneat", MagicMock())
    queue: Queue = Queue(maxsize=2)
    encoder = MagicMock()
    encoder.push.side_effect = lambda inputs: queue.put(["encoded"], timeout=10) or True
    encoder.close_input.side_effect = lambda: queue.put([], timeout=10)
    encoder.pull.side_effect = lambda timeout_ms: SimpleNamespace(tensors=queue.get(timeout=10))
    model = MagicMock()

    throughput = script.measure_throughput(model, object(), encoder, "frame")

    assert throughput.frames == 3
    assert model.segment.call_count == encoder.push.call_count
    assert model.restore_masks.call_args_list == [call(model.segment.return_value, 1280, 720)] * encoder.push.call_count


def test_the_report_takes_its_latencies_and_throughput_from_the_timed_passes(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    helpers = load_script("utils.performance_helpers")
    monkeypatch.setattr(helpers, "pyneat", SimpleNamespace(BenchmarkReport=SimpleNamespace))
    seconds = [0.01 * step for step in range(1, 102)]

    report = helpers.core_report(seconds, helpers.Throughput(frames=1200, seconds=60.0, telemetry=object()))

    assert (report.latency_ms, report.latency_p50_ms) == pytest.approx((510, 510))
    assert (report.latency_p95_ms, report.latency_p99_ms) == pytest.approx((960, 1000))
    assert (report.fps, report.throughput_duration_ms, report.throughput_samples) == (20.0, 60000.0, 1200)


def test_masks_come_back_at_the_frames_size(model: type) -> None:
    # One object covers the left half of its mask and the other the bottom half.
    logits = np.full((2, 256, 256), -4.0, np.float32)
    logits[0, :, :128] = logits[1, 128:] = 4.0

    masks = model.restore_masks(logits, 1280, 720)

    assert masks.shape == (2, 720, 1280) and masks.dtype == np.float32
    assert (masks[0, :, :630] > 0).all() and not (masks[0, :, 650:] > 0).any()
    assert (masks[1, 370:] > 0).all() and not (masks[1, :350] > 0).any()


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_each_components_execution_plan(performance: dict[str, Any]) -> None:
    assert set(performance["components"]) == set(COMPONENTS)
    for item in performance["components"].values():
        plan = item["execution_plan"]
        assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
        assert plan["nodes"] and plan["edges"]


def test_image_encoder_execution_plan_takes_the_benchmark_frame(performance: dict[str, Any]) -> None:
    (frame,) = performance["components"]["image_encoder"]["execution_plan"]["edges"][0]["tensors"]
    assert frame["shape"] == [1, 720, 1280, 3]


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    for component_id, item in performance["components"].items():
        layer_stats, stage_stats = item["mla_layer_stats"], item["mla_stage_stats"]
        assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok"), component_id
        assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), component_id
        assert stage_stats["stages"], component_id


def test_each_component_is_measured_alone(performance: dict[str, Any]) -> None:
    for component_id, item in performance["components"].items():
        assert item["metrics"]["throughput_fps"] > 0, component_id
        assert item["workload"].startswith(f"{component_id} alone:"), component_id
