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
    """Seconds that advance by one with each decoder output, so the timed spans are exact."""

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
        self.pushed = self.pulled = 0

    def tick(self) -> None:
        if self.name == "decoder":
            self.pipeline.clock.seconds += 1

    def run(self, inputs: list[Any], timeout_ms: int) -> list[Any]:
        self.tick()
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
            self.tick()
            tensors = self.frames.popleft()
            self.changed.notify_all()
            return SimpleNamespace(tensors=tensors)

    def close(self) -> None:
        pass


class FakeModel:
    def __init__(self, name: str, pipeline: SimpleNamespace) -> None:
        self.name, self.pipeline = name, pipeline

    def build(self, inputs: list[Any], *, run_options: Any) -> FakeRunner:
        runner = FakeRunner(self.name, run_options.queue_depth, self.pipeline)
        self.pipeline.runners[self.name] = runner
        return runner


@pytest.fixture
def pipeline(load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """performance.py with PyNeat's runners, telemetry and the clock replaced, and short timed passes: two warm-up
    frames, then at least three frames and four seconds."""
    pytest.importorskip("cv2")
    performance = load_script("performance")
    clock = Clock()
    state = SimpleNamespace(performance=performance, clock=clock, runners={}, stall_after=None)
    state.models = {name: FakeModel(name, state) for name in ("backbone", "decoder")}
    monkeypatch.setattr(
        performance,
        "pyneat",
        SimpleNamespace(
            RunOptions=SimpleNamespace,
            TelemetryMonitor=lambda: FakeMonitor(clock),
        ),
    )
    monkeypatch.setattr(performance, "time", clock)
    monkeypatch.setattr(performance, "WARMUP_FRAMES", 2)
    monkeypatch.setattr(performance, "MEASURED_FRAMES", 3)
    monkeypatch.setattr(performance, "MIN_DURATION_S", 4)
    monkeypatch.setattr(performance, "TIMEOUT_MS", 1_000)
    # The CPU bridge between the components has its own inference tests; here it passes the backbone outputs on.
    monkeypatch.setattr(getattr(performance, DETECTOR), "decoder_inputs", staticmethod(lambda outputs: outputs))
    monkeypatch.setattr(getattr(performance, DETECTOR), "frame_tensor", staticmethod(lambda frame: frame))
    return state


def test_failed_prediction_stops_before_timing(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    performance = load_script("performance")
    detector = MagicMock()
    detector.return_value.__enter__.return_value.infer.side_effect = RuntimeError("decoder timed out")
    monkeypatch.setattr(performance, DETECTOR, detector)
    monkeypatch.setattr(performance, "load_inputs", lambda dataset: (Path("frame.jpg"), np.zeros((720, 1280, 3))))
    monkeypatch.setattr(performance, "benchmark", MagicMock())
    args = ["--dataset", f"coco={tmp_path}", "--output", str(tmp_path)]
    for role in ("backbone", "decoder"):
        mpk = tmp_path / f"{role}_mpk.tar.gz"
        mpk.touch()
        args += ["--mpk", f"{role}={mpk}"]

    with pytest.raises(RuntimeError, match="decoder timed out"):
        performance.main(args)

    performance.benchmark.assert_not_called()


def test_timed_passes_exclude_warmup_and_drain_every_frame(pipeline: SimpleNamespace) -> None:
    latencies, throughput = pipeline.performance.benchmark(pipeline.models, np.zeros((720, 1280, 3), np.uint8))

    # Two warm-up frames, then one second per frame until three frames and four seconds have passed.
    assert latencies == [1.0] * 4
    assert (throughput.frames, throughput.seconds) == (4, 4.0)
    # Telemetry starts at the second decoder output of the throughput pass and stops with the measured span.
    assert throughput.telemetry == (8.0, 12.0)
    backbone, decoder = pipeline.runners["backbone"], pipeline.runners["decoder"]
    assert backbone.pushed == backbone.pulled == decoder.pushed == decoder.pulled


def test_stalled_decoder_fails_instead_of_reporting_a_rate(pipeline: SimpleNamespace) -> None:
    pipeline.stall_after = 3
    failures: list[BaseException] = []

    def benchmark() -> None:
        try:
            pipeline.performance.benchmark(pipeline.models, np.zeros((720, 1280, 3), np.uint8))
        except BaseException as error:
            failures.append(error)

    thread = threading.Thread(target=benchmark, daemon=True)
    thread.start()
    thread.join(timeout=10)

    assert not thread.is_alive(), "a stage stayed blocked after the decoder stalled"
    (failure,) = failures
    assert isinstance(failure, RuntimeError) and "decoder stalled" in str(failure)


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_each_components_execution_plan(performance: dict[str, Any]) -> None:
    assert list(performance["components"]) == ["backbone", "decoder"]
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
