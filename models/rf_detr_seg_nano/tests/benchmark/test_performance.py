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

SEGMENTER = "RfDetrSegNano"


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

    def run(self, inputs: list[Any], timeout_ms: int) -> list[Any]:
        if self.name == "decoder":
            self.pipeline.clock.seconds += 1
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
        pass


class FakeModel:
    def __init__(self, name: str, pipeline: SimpleNamespace) -> None:
        self.name, self.pipeline = name, pipeline

    def build(self, inputs: list[Any], *, run_options: Any | None = None) -> FakeRunner:
        depth = run_options.queue_depth if run_options is not None else 1
        runner = FakeRunner(self.name, depth, self.pipeline)
        self.pipeline.runners[self.name] = runner
        return runner


class FakeSegmenter:
    """The class's operations. Each decoder pass advances the clock by one second; box decoding runs, masks do not."""

    def __init__(self, pipeline: SimpleNamespace) -> None:
        self.clock = pipeline.clock
        self.backbone, self.decoder = FakeModel("backbone", pipeline), FakeModel("decoder", pipeline)
        self.boxes_decoded: list[tuple[int, int]] = []
        self.masks_decoded: list[tuple[int, int]] = []

    def __enter__(self) -> FakeSegmenter:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def frame_tensor(self, frame: np.ndarray) -> np.ndarray:
        return frame

    def decoder_inputs(self, outputs: list[Any]) -> list[Any]:
        return outputs

    def box_predictions(self, outputs: list[Any], width: int, height: int) -> None:
        self.boxes_decoded.append((width, height))

    def predictions(self, outputs: list[Any], width: int, height: int) -> None:
        self.masks_decoded.append((width, height))

    def infer(self, frame: np.ndarray, *, timeout_ms: int) -> None:
        self.predictions([frame], frame.shape[1], frame.shape[0])


@pytest.fixture
def pipeline(load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """performance.py with PyNeat's runners, telemetry and the clock replaced, and short timed passes: two warm-up
    frames, then at least three frames and four seconds."""
    pytest.importorskip("cv2")
    performance = load_script("performance")
    clock = Clock()
    state = SimpleNamespace(performance=performance, clock=clock, runners={}, stall_after=None)
    state.segmenter = FakeSegmenter(state)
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
    return state


def test_failed_prediction_stops_before_timing(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    performance = load_script("performance")
    segmenter = MagicMock()
    segmenter.return_value.__enter__.return_value.infer.side_effect = RuntimeError("decoder timed out")
    monkeypatch.setattr(performance, SEGMENTER, segmenter)
    monkeypatch.setattr(
        performance, "load_frame", lambda dataset, images: (Path("frame.jpg"), np.zeros((720, 1280, 3)))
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


def test_timed_passes_decode_boxes_skip_mask_resize_exclude_warmup_and_drain_every_frame(
    pipeline: SimpleNamespace,
) -> None:
    latencies, throughput = pipeline.performance.benchmark(pipeline.segmenter, np.zeros((720, 1280, 3), np.uint8))

    # Two warm-up frames, then one second per frame until at least three frames and four seconds have passed.
    assert latencies == [1.0] * 4
    assert (throughput.frames, throughput.seconds) == (4, 4.0)
    # Telemetry starts at the second completed frame of the throughput pass and stops with the measured span.
    assert throughput.telemetry == (8.0, 12.0)
    backbone, decoder = pipeline.runners["backbone"], pipeline.runners["decoder"]
    assert backbone.pushed == backbone.pulled == decoder.pushed == decoder.pulled
    # Every latency frame (2 warm-up + 4 measured) and every throughput frame runs box decoding without mask resizing.
    assert pipeline.segmenter.boxes_decoded == [(1280, 720)] * (6 + decoder.pulled)
    assert pipeline.segmenter.masks_decoded == []


def test_component_benchmarks_use_real_inputs_preserving_decoder_layout(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cv2")
    performance = load_script("performance")
    helpers = load_script("utils.performance_helpers")

    class FakeTensor:
        def __init__(self, array: np.ndarray, layout: str) -> None:
            self.array, self.layout = array, layout

        def to_numpy(self, *, copy: bool = True) -> np.ndarray:
            return self.array.copy() if copy else self.array

    captured_from_numpy: list[tuple[np.ndarray, bool, str]] = []

    def fake_from_numpy(array: np.ndarray, *, copy: bool, layout: str) -> FakeTensor:
        captured_from_numpy.append((array, copy, layout))
        return FakeTensor(array, layout)

    monkeypatch.setattr(helpers, "pyneat", SimpleNamespace(Tensor=SimpleNamespace(from_numpy=fake_from_numpy)))
    runner = MagicMock()
    runner.run.return_value = ["raw_features", "raw_scores", "raw_boxes"]
    backbone_model = MagicMock()
    backbone_model.build.return_value = runner
    frame_tensor = FakeTensor(np.zeros((720, 640, 3), np.uint8), "HWC")
    raw_decoder = [
        FakeTensor(np.ones((1, 20, 20, 256), np.float32), "NHWC"),
        FakeTensor(np.ones((1, 100, 4), np.float32), "NWC"),
    ]
    segmenter = SimpleNamespace(
        backbone=backbone_model,
        frame_tensor=lambda frame: frame_tensor,
        decoder_inputs=lambda outputs: raw_decoder,
    )

    inputs = helpers.component_inputs(segmenter, np.zeros((720, 1280, 3), np.uint8), timeout_ms=1000)

    runner.close.assert_called_once_with()
    assert inputs["backbone"] == [frame_tensor]
    assert [tensor.layout for tensor in inputs["decoder"]] == ["NHWC", "NWC"]
    assert [(copy, layout) for _, copy, layout in captured_from_numpy] == [(True, "NHWC"), (True, "NWC")]

    recorded: list[Any] = []
    model = MagicMock()
    model.benchmark.side_effect = lambda options: recorded.append(options) or SimpleNamespace(fps=50.0, latency_ms=20.0)
    monkeypatch.setattr(performance, "pyneat", SimpleNamespace(BenchmarkOptions=SimpleNamespace))
    monkeypatch.setattr(
        performance.model_report,
        "from_performance",
        lambda bench, models, workload: SimpleNamespace(workload=workload),
    )

    report = performance.measure_component("decoder", model, inputs["decoder"])

    assert recorded[0].inputs == inputs["decoder"]
    assert "real inputs from the 1280x720 frame" in report.workload


def test_stalled_decoder_fails_instead_of_reporting_a_rate(pipeline: SimpleNamespace) -> None:
    pipeline.stall_after = 3
    failures: list[BaseException] = []

    def benchmark() -> None:
        try:
            pipeline.performance.benchmark(pipeline.segmenter, np.zeros((720, 1280, 3), np.uint8))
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
    assert set(performance["components"]) == {"backbone", "decoder"}
    for item in performance["components"].values():
        plan = item["execution_plan"]
        assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
        assert plan["nodes"] and plan["edges"]


def test_backbone_execution_plan_takes_the_benchmark_frame(performance: dict[str, Any]) -> None:
    (frame,) = performance["components"]["backbone"]["execution_plan"]["edges"][0]["tensors"]
    # Core's execution plan reports the configured input_max_width (MAX_ANTIALIASED_WIDTH = 1248).
    assert frame["shape"] == [1, 720, 1248, 3]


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
