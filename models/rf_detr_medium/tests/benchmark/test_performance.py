from __future__ import annotations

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

DETECTOR = "RfDetrMedium"


class Clock:
    """Seconds that advance by one with each decoder output and one with its boxes, so the timed spans are exact."""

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
        self.stall_after = pipeline.stall_after if name == "decoder" else None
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
            if self.name == "decoder":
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


class FakeDetector:
    """The class's operations. A frame takes two seconds: one in the decoder and one to decode its boxes."""

    def __init__(self, pipeline: SimpleNamespace) -> None:
        self.clock = pipeline.clock
        self.backbone, self.decoder = FakeModel("backbone", pipeline), FakeModel("decoder", pipeline)
        self.decoded: list[tuple[int, int]] = []

    def __enter__(self) -> FakeDetector:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def frame_tensor(self, frame: np.ndarray) -> np.ndarray:
        return frame

    def decoder_inputs(self, outputs: list[Any]) -> list[Any]:
        return outputs

    def detections(self, outputs: list[Any], width: int, height: int) -> None:
        self.clock.seconds += 1
        self.decoded.append((width, height))

    def infer(self, frame: np.ndarray, *, timeout_ms: int) -> None:
        self.clock.seconds += 1
        self.detections([frame], frame.shape[1], frame.shape[0])


@pytest.fixture
def pipeline(load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """performance.py with PyNeat's runners, telemetry and the clock replaced, and short timed passes: two warm-up
    frames, then at least three frames and four seconds."""
    pytest.importorskip("cv2")
    performance = load_script("performance")
    clock = Clock()
    monitor = FakeMonitor(clock)
    state = SimpleNamespace(performance=performance, clock=clock, monitor=monitor, runners={}, stall_after=None)
    state.detector = FakeDetector(state)
    monkeypatch.setattr(
        performance,
        "pyneat",
        SimpleNamespace(
            RunOptions=SimpleNamespace,
            TelemetryMonitor=lambda: monitor,
        ),
    )
    monkeypatch.setattr(performance, "time", clock)
    monkeypatch.setattr(performance, "WARMUP_FRAMES", 2)
    monkeypatch.setattr(performance, "MEASURED_FRAMES", 3)
    monkeypatch.setattr(performance, "MIN_DURATION_S", 4)
    monkeypatch.setattr(performance, "TIMEOUT_MS", 1_000)
    return state


def test_failed_prediction_stops_before_timing(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    performance = load_script("performance")
    detector = MagicMock()
    detector.return_value.__enter__.return_value.infer.side_effect = RuntimeError("decoder timed out")
    monkeypatch.setattr(performance, DETECTOR, detector)
    monkeypatch.setattr(
        performance, "load_inputs", lambda dataset, images_dir="val2017": (Path("frame.jpg"), np.zeros((720, 1280, 3)))
    )
    monkeypatch.setattr(performance, "benchmark", MagicMock())
    args = ["--dataset", f"coco={tmp_path}", "--output", str(tmp_path)]
    for role in ("backbone", "decoder"):
        mpk = tmp_path / f"{role}_mpk.tar.gz"
        mpk.touch()
        args += ["--mpk", f"{role}={mpk}"]

    with pytest.raises(RuntimeError, match="decoder timed out"):
        performance.main(args)

    performance.benchmark.assert_not_called()


def test_timed_passes_cover_box_decoding_exclude_warmup_and_drain_every_frame(pipeline: SimpleNamespace) -> None:
    latencies, throughput = pipeline.performance.benchmark(pipeline.detector, np.zeros((720, 1280, 3), np.uint8))

    # Two warm-up frames, then two seconds per frame until three frames and four seconds have passed.
    assert latencies == [2.0] * 3
    assert (throughput.frames, throughput.seconds) == (3, 6.0)
    # Telemetry starts at the second decoded frame of the throughput pass and stops with the measured span.
    assert throughput.telemetry == (14.0, 20.0)
    backbone, decoder = pipeline.runners["backbone"], pipeline.runners["decoder"]
    assert backbone.pushed == backbone.pulled == decoder.pushed == decoder.pulled
    assert backbone.closed and decoder.closed
    # Five frames of the latency pass, then each frame of the throughput pass, in the 720p frame's pixels.
    assert pipeline.detector.decoded == [(1280, 720)] * (5 + decoder.pulled)


def test_stalled_decoder_fails_instead_of_reporting_a_rate(pipeline: SimpleNamespace) -> None:
    pipeline.stall_after = 3
    failures: list[BaseException] = []

    def benchmark() -> None:
        try:
            pipeline.performance.benchmark(pipeline.detector, np.zeros((720, 1280, 3), np.uint8))
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=benchmark, daemon=True)
    thread.start()
    thread.join(timeout=10)

    assert not thread.is_alive(), "a stage stayed blocked after the decoder stalled"
    (failure,) = failures
    assert isinstance(failure, RuntimeError) and "decoder stalled" in str(failure)
    assert not pipeline.monitor.running()
    assert pipeline.runners["backbone"].closed and pipeline.runners["decoder"].closed


def test_stage_failure_stops_telemetry_and_closes_runners(pipeline: SimpleNamespace) -> None:
    calls = 0

    def fail_during_measured_span(outputs: list[Any], width: int, height: int) -> None:
        nonlocal calls
        calls += 1
        # Fail after warmup frames have started telemetry in the throughput pass.
        if calls == 8:
            raise ValueError("decode failed")
        pipeline.clock.seconds += 1

    pipeline.detector.detections = fail_during_measured_span

    with pytest.raises(ValueError, match="decode failed"):
        pipeline.performance.benchmark(pipeline.detector, np.zeros((720, 1280, 3), np.uint8))

    assert not pipeline.monitor.running()
    assert pipeline.runners["backbone"].closed and pipeline.runners["decoder"].closed


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_each_components_execution_plan(performance: dict[str, Any]) -> None:
    assert set(performance["components"]) == {"backbone", "decoder"}
    for item in performance["components"].values():
        plan = item["execution_plan"]
        assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
        assert plan["nodes"] and plan["edges"]


def test_backbone_execution_plan_takes_the_benchmark_frame(performance: dict[str, Any]) -> None:
    (frame,) = performance["components"]["backbone"]["execution_plan"]["edges"][0]["tensors"]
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


def test_component_benchmarks_use_real_inputs_preserving_decoder_layout(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cv2")
    performance = load_script("performance")
    created: list[tuple[bool, Any]] = []

    class FakeTensor:
        def __init__(self, array: np.ndarray, layout: str) -> None:
            self.array = array
            self.layout = layout

        def to_numpy(self, copy: bool = True) -> np.ndarray:
            return self.array.copy() if copy else self.array

    def from_numpy(array: np.ndarray, *, copy: bool = True, layout: Any = None) -> FakeTensor:
        tensor = FakeTensor(np.array(array), layout)
        created.append((copy, layout))
        return tensor

    backbone_runner = MagicMock()
    backbone_runner.run.return_value = ["raw"]
    raw_decoder = [
        FakeTensor(np.zeros((1, 24, 24, 256), np.float32), "HWC"),
        FakeTensor(np.zeros((1, 300, 4), np.float32), "Unknown"),
    ]
    detector = MagicMock()
    detector.frame_tensor.return_value = "frame-tensor"
    detector.backbone.build.return_value = backbone_runner
    detector.decoder_inputs.return_value = raw_decoder

    monkeypatch.setattr(performance.pyneat, "Tensor", SimpleNamespace(from_numpy=from_numpy), raising=False)

    inputs = performance.component_inputs(detector, np.zeros((720, 1280, 3), np.uint8), timeout_ms=1_000)

    backbone_runner.close.assert_called_once()
    assert inputs["backbone"] == ["frame-tensor"]
    assert len(inputs["decoder"]) == 2
    assert created == [(True, "HWC"), (True, "Unknown")]

    seen: dict[str, Any] = {}
    monkeypatch.setattr(performance.pyneat, "BenchmarkOptions", SimpleNamespace, raising=False)
    monkeypatch.setattr(
        performance.model_report,
        "from_performance",
        lambda bench, models, workload: seen.setdefault("workload", workload),
    )
    model = MagicMock()
    model.benchmark.return_value = SimpleNamespace(fps=780.0, latency_ms=5.1)

    performance.measure_component("decoder", model, inputs["decoder"])

    options = model.benchmark.call_args.args[0]
    assert options.inputs == inputs["decoder"]
    assert "real inputs" in seen["workload"] and "synthetic" not in seen["workload"]
