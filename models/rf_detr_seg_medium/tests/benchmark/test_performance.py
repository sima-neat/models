from __future__ import annotations

import queue
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

CLASS = "RfDetrSegMedium"
IMAGE_SIZE = 432


def run_main(
    performance: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    segmenter_class: MagicMock,
    tmp_path: Path,
    image: np.ndarray,
) -> None:
    """Run main() on two locally named MPKs and one dataset image, with the segmenter class replaced."""
    monkeypatch.setattr(performance, "load_inputs", lambda dataset: (Path("frame.jpg"), image))
    monkeypatch.setattr(performance, CLASS, segmenter_class)
    args = ["--dataset", f"coco={tmp_path}", "--output", str(tmp_path)]
    for role in ("backbone", "decoder"):
        mpk = tmp_path / f"rf_detr_seg_medium_w8a16_w16a16_{role}_mpk.tar.gz"
        mpk.touch()
        args += ["--mpk", f"{role}={mpk}"]
    performance.main(args)


def test_failed_prediction_stops_before_timing(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    performance = load_script("performance")
    segmenter_class = MagicMock()
    segmenter_class.return_value.__enter__.return_value.infer.side_effect = RuntimeError("decoder timed out")
    monkeypatch.setattr(performance, "benchmark", MagicMock())

    with pytest.raises(RuntimeError, match="decoder timed out"):
        run_main(performance, monkeypatch, segmenter_class, tmp_path, np.zeros((32, 32, 3), np.uint8))

    performance.benchmark.assert_not_called()


def test_backbone_alone_reports_the_prepared_tensor(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cv2")
    performance = load_script("performance")
    requests: list[Any] = []
    model = SimpleNamespace(benchmark=lambda options: requests.append(options) or SimpleNamespace(fps=1, latency_ms=1))
    monkeypatch.setattr(performance, "pyneat", SimpleNamespace(BenchmarkOptions=SimpleNamespace))
    monkeypatch.setattr(performance.model_report, "from_performance", lambda *args, workload: workload)
    prepared = object()

    backbone = performance.measure_component("backbone", model, [prepared])
    decoder = performance.measure_component("decoder", model)

    assert requests[0].inputs == [prepared] and not hasattr(requests[1], "inputs")
    assert backbone.startswith(f"backbone alone: the prepared float32 {IMAGE_SIZE}x{IMAGE_SIZE}x3 tensor")
    assert decoder.startswith("decoder alone: Core's synthetic inputs")


def test_throughput_samples_telemetry_only_over_the_measured_span(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cv2")
    performance = load_script("performance")

    class FakeRunner:
        def __init__(self) -> None:
            self.items: queue.Queue[list[Any] | None] = queue.Queue(maxsize=4)

        def push(self, inputs: list[Any]) -> bool:
            self.items.put(inputs)
            return True

        def close_input(self) -> None:
            self.items.put(None)

        def pull(self, timeout_ms: int) -> SimpleNamespace:
            item = self.items.get(timeout=timeout_ms / 1000)
            return SimpleNamespace(tensors=[] if item is None else item)

    events: list[str] = []
    telemetry = object()

    class FakeMonitor:
        def start(self) -> None:
            events.append("start")

        def running(self) -> bool:
            return events[-1:] != ["stop"]

        def stop(self) -> object:
            events.append("stop")
            return telemetry

    bridged: list[Any] = []
    monkeypatch.setattr(performance, "pyneat", SimpleNamespace(TelemetryMonitor=FakeMonitor))
    monkeypatch.setattr(performance, "WARMUP_FRAMES", 2)
    monkeypatch.setattr(performance, "MEASURED_FRAMES", 3)
    monkeypatch.setattr(performance, "MIN_DURATION_S", 0)
    decoder_inputs = classmethod(lambda cls, outputs: bridged.append(outputs) or outputs)
    monkeypatch.setattr(getattr(performance, CLASS), "decoder_inputs", decoder_inputs)

    throughput = performance.measure_throughput(FakeRunner(), FakeRunner(), "prepared")

    assert events == ["start", "stop"]
    # Every backbone output of the warm-up and the measured span reached the decoder.
    assert len(bridged) >= 2 + 3
    assert throughput.telemetry is telemetry
    assert throughput.frames >= 3


def test_missing_output_reports_the_stalled_component(load_script: Callable[[str], ModuleType]) -> None:
    runner = MagicMock(**{"pull.return_value": None})

    with pytest.raises(RuntimeError, match="decoder stalled: 0 of 1"):
        list(load_script("performance").drain(runner, "decoder", {"decoder": 1}))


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


def test_backbone_execution_plan_takes_the_prepared_image(performance: dict[str, Any]) -> None:
    edges = performance["components"]["backbone"]["execution_plan"]["edges"]
    shapes = [tensor.get("shape", []) for edge in edges for tensor in edge.get("tensors", [])]
    assert any(shape[-3:] == [IMAGE_SIZE, IMAGE_SIZE, 3] for shape in shapes)
    assert [1, 720, 1280, 3] not in shapes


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
