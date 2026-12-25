"""Host checks of the performance script's stages, frame counting and failure handling."""

from __future__ import annotations

import queue
import threading
import time
import weakref
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

FRAME = np.zeros((720, 1280, 3), np.uint8)


@pytest.fixture
def performance_script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("performance")


class Runner:
    """Answers each pushed input with compute(input) in order. A full queue blocks push until a pull or the end."""

    def __init__(self, compute: Callable[[Any], Any] = lambda value: value, limit: int | None = None) -> None:
        self.compute, self.limit = compute, limit
        self.queue: queue.Queue = queue.Queue(maxsize=4)
        self.accepted, self.ended = 0, threading.Event()

    def push(self, inputs: list[Any]) -> bool:
        while not self.ended.is_set():
            try:
                self.queue.put(inputs[0], timeout=0.01)
            except queue.Full:
                continue
            self.accepted += 1
            return True
        return False

    def pull(self, timeout_ms: int) -> SimpleNamespace | None:
        deadline = time.monotonic() + timeout_ms / 1000
        if self.limit is not None and self.accepted >= self.limit:
            return None
        while time.monotonic() < deadline:
            try:
                return SimpleNamespace(tensors=[self.compute(self.queue.get(timeout=0.01))])
            except queue.Empty:
                if self.ended.is_set():
                    return None
        return None

    def close_input(self) -> None:
        self.ended.set()


class Detector:
    """Numbers each frame, so that a detection paired with another frame's proposals fails."""

    def __init__(self) -> None:
        self.pushed, self.decoded = 0, []

    def frame_tensor(self, frame: np.ndarray) -> int:
        self.pushed += 1
        return self.pushed

    def box_head_inputs(self, outputs: list[int], width: int, height: int) -> tuple[list[int], int]:
        assert (width, height) == (1280, 720)
        return outputs, outputs[0]

    def detections(self, outputs: list[int], proposals: int, width: int, height: int) -> None:
        assert outputs == [proposals]
        self.decoded.append(proposals)


@pytest.fixture
def short_run(performance_script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    monkeypatch.setattr(performance_script, "WARMUP_FRAMES", 5)
    monkeypatch.setattr(performance_script, "MEASURED_FRAMES", 20)
    monkeypatch.setattr(performance_script, "MIN_DURATION_S", 0)
    monkeypatch.setattr(performance_script, "TIMEOUT_MS", 500)
    monitor = MagicMock()
    monitor.running.return_value = True
    monkeypatch.setattr(performance_script.pyneat, "TelemetryMonitor", lambda: monitor)
    return monitor


def test_throughput_counts_decoded_frames_after_the_warm_up(
    performance_script: ModuleType, short_run: MagicMock
) -> None:
    detector = Detector()

    throughput = performance_script.measure_throughput(detector, FRAME, Runner(), Runner())

    assert throughput.frames == 20 and throughput.seconds > 0
    # Every frame pushed comes out once and in order, including those in flight when the span ended.
    assert detector.decoded == list(range(1, detector.pushed + 1))


def test_a_stalled_box_head_fails_the_measurement(performance_script: ModuleType, short_run: MagicMock) -> None:
    with pytest.raises(RuntimeError, match="stalled"):
        performance_script.measure_throughput(Detector(), FRAME, Runner(), Runner(limit=8))

    short_run.stop.assert_called()


@pytest.mark.parametrize("stage", ["box_head_inputs", "detections"])
def test_a_failed_cpu_step_ends_every_stage(
    stage: str, performance_script: ModuleType, short_run: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = Detector()
    monkeypatch.setattr(detector, stage, MagicMock(side_effect=ValueError("bad frame")))

    with pytest.raises(ValueError, match="bad frame"):
        performance_script.measure_throughput(detector, FRAME, Runner(), Runner())

    names = {thread.name for thread in threading.enumerate()}
    assert not names & {"push_frames", "forward_regions", "decode_boxes"}


def test_drain_tells_the_end_of_stream_from_a_timeout(performance_script: ModuleType) -> None:
    def runner() -> SimpleNamespace:
        outputs = iter([SimpleNamespace(tensors=[1]), None])
        return SimpleNamespace(pull=lambda timeout: next(outputs))

    assert list(performance_script.drain(runner(), "box head", {"box head": 1}, 10)) == [[1]]
    with pytest.raises(RuntimeError, match="1 of 2"):
        list(performance_script.drain(runner(), "box head", {"box head": 2}, 10))


def test_drain_keeps_no_output_that_the_caller_released(performance_script: ModuleType) -> None:
    class Output:
        pass

    outputs = (SimpleNamespace(tensors=[Output()]) if frame == 0 else None for frame in range(2))
    drained = performance_script.drain(
        SimpleNamespace(pull=lambda timeout: next(outputs)), "backbone", {"backbone": 1}, 10
    )

    tensors = next(drained)
    alive = weakref.ref(tensors[0])
    del tensors

    assert alive() is None


def test_a_failed_prediction_stops_before_timing(
    performance_script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    detector = MagicMock()
    detector.return_value.__enter__.return_value.infer.side_effect = RuntimeError("box head timed out")
    monkeypatch.setattr(performance_script, "FasterRcnnResnet50FpnV2", detector)
    monkeypatch.setattr(performance_script, "load_frame", lambda dataset, images: (Path("frame.jpg"), FRAME))
    monkeypatch.setattr(performance_script, "benchmark", MagicMock())
    args = ["--dataset", f"coco-2017-val={tmp_path}", "--output", str(tmp_path / "report")]
    for role in ("backbone", "box_head"):
        mpk = tmp_path / f"faster_rcnn_resnet50_fpn_v2_w8a8_{role}_mpk.tar.gz"
        mpk.touch()
        args += ["--mpk", f"{role}={mpk}"]

    with pytest.raises(RuntimeError, match="box head timed out"):
        performance_script.main(args)

    performance_script.benchmark.assert_not_called()


def test_the_workload_names_the_frame_the_input_and_the_cpu_steps(
    performance_script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    report = MagicMock()
    monkeypatch.setattr(performance_script.model_report, "from_performance", report)
    monkeypatch.setattr(performance_script.pyneat, "BenchmarkReport", SimpleNamespace, raising=False)
    throughput = performance_script.Throughput(1000, 50.0, object())

    performance_script.save_report(tmp_path, "coco-2017-val frame.jpg", [0.01, 0.03], throughput, {}, {})

    core, _ = report.call_args.args
    assert (core.fps, core.latency_ms) == (20.0, pytest.approx(20.0))
    workload = report.call_args.kwargs["workload"]
    assert workload.startswith("coco-2017-val frame.jpg in a 1280x720 RGB frame")
    assert "letterboxed to 1344x800" in workload and "300 proposals and RoIAlign on the CPU" in workload


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


@pytest.mark.parametrize("component", ["backbone", "box_head"])
def test_performance_records_each_components_plan_and_mla_stats(performance: dict[str, Any], component: str) -> None:
    measured = performance["components"][component]
    plan = measured["execution_plan"]
    assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
    assert plan["nodes"] and plan["edges"]
    layer_stats, stage_stats = measured["mla_layer_stats"], measured["mla_stage_stats"]
    assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok")
    assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), "Core returned no MLA layer latency"
    assert stage_stats["stages"], "Core returned no MLA stage latency"
