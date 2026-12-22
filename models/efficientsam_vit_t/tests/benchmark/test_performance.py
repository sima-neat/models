from __future__ import annotations

import inspect
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

MODEL = "EfficientsamVitT"
COMPONENTS = ("image_encoder", "prompt_decoder")


class Clock:
    """Seconds that advance by one with each decoder output and one with its mask, so the timed spans are exact."""

    def __init__(self) -> None:
        self.seconds = 0.0

    def perf_counter(self) -> float:
        return self.seconds


class FakeMonitor:
    """Board telemetry whose result is the clock span it covered."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.started: float | None = None

    def start(self) -> None:
        self.started = self.clock.seconds

    def running(self) -> bool:
        return self.started is not None

    def stop(self) -> tuple[float, float]:
        span = (self.started, self.clock.seconds)
        self.started = None
        return span


class FakeRunner:
    """Core's runner contract: push waits while the queue holds its depth and fails once input is closed, pull
    returns an empty sample at end of stream and None on a timeout. A stalling runner keeps a frame it holds after
    its first `stall_after` outputs."""

    def __init__(self, name: str, depth: int, pipeline: SimpleNamespace) -> None:
        self.name, self.depth, self.pipeline = name, depth, pipeline
        self.stall_after = pipeline.stall_after if name == "prompt_decoder" else None
        self.frames: deque[list[Any]] = deque()
        self.changed = threading.Condition()
        self.input_closed = False
        self.closed = False
        self.pushed = self.pulled = 0

    def run(self, inputs: list[Any], timeout_ms: int) -> list[Any]:
        return list(inputs)

    def push(self, inputs: list[Any]) -> bool:
        with self.changed:
            self.changed.wait_for(lambda: self.input_closed or len(self.frames) < self.depth)
            if self.input_closed:
                return False
            self.frames.append(list(inputs))
            self.pushed += 1
            self.changed.notify_all()
            return True

    def close_input(self) -> None:
        with self.changed:
            self.input_closed = True
            self.changed.notify_all()

    def pull(self, timeout_ms: int) -> SimpleNamespace | None:
        with self.changed:
            if not self.changed.wait_for(lambda: self.frames or self.input_closed, timeout_ms / 1000):
                return None
            if not self.frames:
                return SimpleNamespace(tensors=[])
            if self.pulled == self.stall_after:
                return None
            self.pulled += 1
            if self.name == "prompt_decoder":
                self.pipeline.clock.seconds += 1
            tensors = self.frames.popleft()
            self.changed.notify_all()
            return SimpleNamespace(tensors=tensors)

    def close(self) -> None:
        self.closed = True


class FakeModel:
    def __init__(self, name: str, pipeline: SimpleNamespace) -> None:
        self.name, self.pipeline = name, pipeline

    def build(self, inputs: list[Any], *, run_options: Any) -> FakeRunner:
        runner = FakeRunner(self.name, run_options.queue_depth, self.pipeline)
        self.pipeline.runners[self.name] = runner
        return runner


class FakeSegmenter:
    """The class's operations. A frame takes two seconds: one in the decoder and one to build its mask."""

    def __init__(self, pipeline: SimpleNamespace) -> None:
        self.clock = pipeline.clock
        self.image_encoder = FakeModel("image_encoder", pipeline)
        self.prompt_decoder = FakeModel("prompt_decoder", pipeline)
        self.prompts: list[tuple[list[Any], list[str], tuple[int, int]]] = []
        self.masks: list[tuple[int, int]] = []

    def __enter__(self) -> FakeSegmenter:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def frame_tensor(self, frame: np.ndarray) -> np.ndarray:
        return frame

    def prompt_array(self, points: list[Any], types: list[str], size: tuple[int, int]) -> str:
        self.prompts.append((points, types, size))
        return "points"

    def decoder_inputs(self, encoded: list[Any], prompt: Any) -> list[Any]:
        return [*encoded, prompt]

    def mask(self, decoded: list[Any], width: int, height: int) -> None:
        self.clock.seconds += 1
        self.masks.append((width, height))

    def infer(self, frame: np.ndarray, points: list[Any], types: list[str], *, timeout_ms: int) -> None:
        self.clock.seconds += 1
        self.prompt_array(points, types, frame.shape[:2])
        self.mask([frame], frame.shape[1], frame.shape[0])


@pytest.fixture
def pipeline(load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """performance.py with PyNeat's runners, telemetry and the clock replaced, and short timed passes: two warm-up
    frames, then at least three frames and four seconds."""
    pytest.importorskip("cv2")
    performance = load_script("performance")
    clock = Clock()
    monitor = FakeMonitor(clock)
    state = SimpleNamespace(performance=performance, clock=clock, monitor=monitor, runners={}, stall_after=None)
    state.model = FakeSegmenter(state)
    monkeypatch.setattr(performance, "pyneat", SimpleNamespace(TelemetryMonitor=lambda: monitor))
    monkeypatch.setattr(performance, "time", clock)
    monkeypatch.setattr(performance, "WARMUP_FRAMES", 2)
    monkeypatch.setattr(performance, "MEASURED_FRAMES", 3)
    monkeypatch.setattr(performance, "MIN_DURATION_S", 4)
    monkeypatch.setattr(performance, "TIMEOUT_MS", 1_000)
    return state


def _arguments(tmp_path: Path) -> list[str]:
    arguments = ["--output", str(tmp_path / "report")]
    for role in COMPONENTS:
        mpk = tmp_path / f"efficientsam_vit_t_w8a8_{role}_mpk.tar.gz"
        mpk.touch()
        arguments += ["--mpk", f"{role}={mpk}"]
    return arguments


@pytest.mark.parametrize(
    ("result", "message"),
    [(RuntimeError("decoder timed out"), "decoder timed out"), (np.zeros((720, 1280), bool), "IoU 0.000, below 0.5")],
)
def test_a_failed_or_wrong_prediction_stops_before_timing(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, result: Any, message: str
) -> None:
    pytest.importorskip("cv2")
    performance = load_script("performance")
    model = MagicMock()
    infer = model.return_value.__enter__.return_value.infer
    if isinstance(result, Exception):
        infer.side_effect = result
    else:
        infer.return_value = result
    monkeypatch.setattr(performance, MODEL, model)
    monkeypatch.setattr(performance, "benchmark", MagicMock())

    with pytest.raises(RuntimeError, match=message):
        performance.main(_arguments(tmp_path))

    performance.benchmark.assert_not_called()
    # The prediction ran on the scene with the box prompt around its object.
    (frame, points, types), _ = infer.call_args
    assert frame.shape == (720, 1280, 3)
    assert (points, types) == (performance.POINTS, performance.TYPES)


def test_timed_passes_cover_the_mask_exclude_warmup_and_drain_every_frame(pipeline: SimpleNamespace) -> None:
    latencies, throughput = pipeline.performance.benchmark(pipeline.model, np.zeros((720, 1280, 3), np.uint8))

    # Two warm-up frames, then two seconds per frame until three frames and four seconds have passed.
    assert latencies == [2.0] * 3
    assert (throughput.frames, throughput.seconds) == (3, 6.0)
    # Telemetry starts at the second mask of the throughput pass and stops with the measured span.
    assert throughput.telemetry == (14.0, 20.0)
    encoder, decoder = pipeline.runners["image_encoder"], pipeline.runners["prompt_decoder"]
    assert encoder.pushed == encoder.pulled == decoder.pushed == decoder.pulled
    assert encoder.closed and decoder.closed
    # Five frames of the latency pass, then each frame of the throughput pass, in the 720p frame's pixels.
    assert pipeline.model.masks == [(1280, 720)] * (5 + decoder.pulled)
    # The CPU normalizes the box prompt for every frame, as infer() does, and once to build the decoder's runner.
    prompt = (pipeline.performance.POINTS, pipeline.performance.TYPES, (720, 1280))
    assert pipeline.model.prompts == [prompt] * (5 + 1 + decoder.pushed)


def test_stalled_decoder_fails_instead_of_reporting_a_rate(pipeline: SimpleNamespace) -> None:
    pipeline.stall_after = 3
    failures: list[BaseException] = []

    def benchmark() -> None:
        try:
            pipeline.performance.benchmark(pipeline.model, np.zeros((720, 1280, 3), np.uint8))
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=benchmark, daemon=True)
    thread.start()
    thread.join(timeout=10)

    assert not thread.is_alive(), "a stage stayed blocked after the decoder stalled"
    (failure,) = failures
    assert isinstance(failure, RuntimeError) and "prompt decoder stalled" in str(failure)
    assert not pipeline.monitor.running()
    assert pipeline.runners["image_encoder"].closed and pipeline.runners["prompt_decoder"].closed


def test_stage_failure_stops_telemetry_and_closes_runners(pipeline: SimpleNamespace) -> None:
    calls = 0

    def fail_during_measured_span(decoded: list[Any], width: int, height: int) -> None:
        nonlocal calls
        calls += 1
        # Fail after warmup frames have started telemetry in the throughput pass.
        if calls == 8:
            raise ValueError("mask failed")
        pipeline.clock.seconds += 1

    pipeline.model.mask = fail_during_measured_span

    with pytest.raises(ValueError, match="mask failed"):
        pipeline.performance.benchmark(pipeline.model, np.zeros((720, 1280, 3), np.uint8))

    assert not pipeline.monitor.running()
    assert pipeline.runners["image_encoder"].closed and pipeline.runners["prompt_decoder"].closed


def test_the_benchmark_scene_is_fixed_and_its_object_fills_the_prompt_box(
    load_script: Callable[[str], ModuleType],
) -> None:
    pytest.importorskip("cv2")
    performance = load_script("performance")
    first, second = performance.scene(performance.OBJECT_BOX), performance.scene(performance.OBJECT_BOX)

    assert (first.shape, first.dtype) == ((720, 1280, 3), np.uint8)
    np.testing.assert_array_equal(first, second)
    # main() builds the model at its default frame capacity, which must hold the scene.
    capacity = inspect.signature(performance.EfficientsamVitT).parameters
    assert (capacity["max_frame_height"].default, capacity["max_frame_width"].default) == first.shape[:2]
    x0, y0, x1, y1 = (int(value) for value in performance.OBJECT_BOX)
    centre = first[(y0 + y1) // 2, (x0 + x1) // 2]
    assert abs(int(centre[0]) - 200) < 20 and abs(int(centre[2]) - 40) < 20
    assert not performance.object_mask(performance.OBJECT_BOX)[: y0 + 20].any()


class _Tensor:
    """PyNeat's tensor: the array, the memory it lives in, and cvu(), which copies it to EV74 memory."""

    def __init__(self, array: np.ndarray, copy: bool = True, **options: Any) -> None:
        self.array = np.array(array) if copy else array
        self.options = options

    def to_numpy(self, copy: bool = True) -> np.ndarray:
        return self.array.copy() if copy else self.array

    def cvu(self) -> _Tensor:
        return _Tensor(self.array, memory="EV74")


class _Runner:
    def __init__(self, predict: Callable[..., list[np.ndarray]]) -> None:
        self.predict, self.inputs, self.closed = predict, [], False

    def run(self, inputs: list[_Tensor], timeout_ms: int) -> list[_Tensor]:
        self.inputs.append(inputs)
        return [_Tensor(array) for array in self.predict(*(tensor.array for tensor in inputs))]

    def close(self) -> None:
        self.closed = True


def _segmenter_pyneat(runners: dict[str, _Runner]) -> MagicMock:
    """PyNeat with each MPK's runner computing its outputs on the host."""
    pyneat = MagicMock()
    pyneat.Tensor.from_numpy.side_effect = _Tensor

    def model(path: str, options: Any) -> SimpleNamespace:
        (component,) = [name for name in runners if name in Path(path).name]
        return SimpleNamespace(build=lambda inputs, **_: runners[component])

    pyneat.Model.side_effect = model
    return pyneat


def test_the_command_saves_the_best_mask_for_a_box_upsampled_to_the_image(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    inference = load_script("inference")
    image = tmp_path / "image.png"
    assert cv2.imwrite(str(image), np.full((60, 80, 3), 128, np.uint8))
    for role in COMPONENTS:
        (tmp_path / f"efficientsam_vit_t_w8a8_{role}_mpk.tar.gz").touch()

    def decode(embeddings: np.ndarray, points: np.ndarray) -> list[np.ndarray]:
        # The best-scored mask covers the left half; a worse-scored one covers everything.
        masks = np.full((1, 256, 256, 3), -5.0, np.float32)
        masks[0, :, :128, 2] = masks[0, :, :, 0] = 5.0
        return [np.asarray([[[0.2, 0.1, 0.9]]], np.float32), masks]

    runners = {
        "image_encoder": _Runner(lambda frame: [np.zeros((1, 64, 64, 256), np.float32)]),
        "prompt_decoder": _Runner(decode),
    }
    monkeypatch.setattr(inference, "pyneat", _segmenter_pyneat(runners))
    arguments = ["--model-package-dir", str(tmp_path), "--input", str(image), "--box", "8", "6", "40", "30"]

    assert inference.main([*arguments, "--output", str(tmp_path / "mask.png")]) == 0

    assert capsys.readouterr().out.strip() == f"mask: {60 * 40} of {60 * 80} pixels"
    mask = cv2.imread(str(tmp_path / "mask.png"), cv2.IMREAD_GRAYSCALE)
    assert (mask[:, :39] == 255).all() and not mask[:, 41:].any()
    # The decoder read the encoder's embedding copied to EV74 memory, and the box's corners normalized to the image.
    ((embeddings, points),) = runners["prompt_decoder"].inputs
    assert embeddings.options == {"memory": "EV74"}
    expected = inference.EfficientsamVitT.prompt_array(
        [(8, 6), (40, 30)], ["box_top_left", "box_bottom_right"], (60, 80)
    )
    np.testing.assert_array_equal(points.array, expected)
    assert runners["image_encoder"].closed and runners["prompt_decoder"].closed


def test_masks_in_another_layout_or_with_non_finite_values_are_refused(
    load_script: Callable[[str], ModuleType],
) -> None:
    pytest.importorskip("cv2")
    model_class = load_script("inference").EfficientsamVitT
    # mask() reads only the class's dimensions, so the test needs no package.
    model = model_class.__new__(model_class)
    scores = _Tensor(np.asarray([[[0.2, 0.9, 0.1]]], np.float32))
    masks = np.zeros((1, 256, 256, 3), np.float32)

    with pytest.raises(RuntimeError, match="unexpected prompt decoder outputs"):
        model.mask([scores, _Tensor(masks.transpose(0, 3, 1, 2))], 1280, 720)
    masks[0, 0, 0, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        model.mask([scores, _Tensor(masks)], 1280, 720)


def test_component_benchmarks_use_real_inputs(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cv2")
    performance = load_script("performance")
    encoder_runner = MagicMock()
    encoder_runner.run.return_value = ["embedding"]
    model = MagicMock()
    model.frame_tensor.return_value = "frame-tensor"
    model.image_encoder.build.return_value = encoder_runner
    model.decoder_inputs.side_effect = lambda encoded, prompt: [*encoded, prompt]

    inputs = performance.component_inputs(model, np.zeros((720, 1280, 3), np.uint8), "points", timeout_ms=1_000)

    encoder_runner.close.assert_called_once()
    assert inputs == {"image_encoder": ["frame-tensor"], "prompt_decoder": ["embedding", "points"]}

    seen: dict[str, Any] = {}
    monkeypatch.setattr(performance.pyneat, "BenchmarkOptions", SimpleNamespace, raising=False)
    monkeypatch.setattr(
        performance.model_report,
        "from_performance",
        lambda bench, models, workload: seen.setdefault("workload", workload),
    )
    component = MagicMock()
    component.benchmark.return_value = SimpleNamespace(fps=50.0, latency_ms=20.0)

    performance.measure_component("prompt_decoder", component, inputs["prompt_decoder"])

    options = component.benchmark.call_args.args[0]
    assert options.inputs == inputs["prompt_decoder"]
    assert "real inputs" in seen["workload"] and "synthetic" not in seen["workload"]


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
