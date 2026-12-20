"""Host checks of the performance script's prediction check, frame counting and timed overlap; the board run is the
measurement."""

import threading
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


@pytest.fixture
def performance_script(load_script):
    return load_script("performance")


def test_drain_checks_eos_counts_and_accepts_optional_sample(performance_script):
    class Run:
        def __init__(self):
            self.outputs = iter([types.SimpleNamespace(tensors=[1]), None])

        def pull(self, timeout):
            return next(self.outputs)

    assert list(performance_script.drain(Run(), "decoder", {"decoder": 1})) == [[1]]
    with pytest.raises(RuntimeError, match="1 of 2"):
        list(performance_script.drain(Run(), "decoder", {"decoder": 2}))


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_a_frame_counts_only_with_both_decoder_heads(performance_script, count):
    outputs = [object()] * count
    if count == 2:
        performance_script.require_heads(outputs)
    else:
        with pytest.raises(RuntimeError, match="pred_boxes and pred_logits"):
            performance_script.require_heads(outputs)


def run_main(performance_script, monkeypatch, tmp_path, detector_class):
    """Run main() on two staged MPKs with the selected frame and a stand-in detector class."""
    frame = np.zeros((720, 1280, 3), np.uint8)
    monkeypatch.setattr(performance_script, "DfineN", detector_class)
    monkeypatch.setattr(performance_script, "load_inputs", lambda dataset: (Path("frame.jpg"), frame))
    args = ["--dataset", f"coco-2017-val={tmp_path}", "--output", str(tmp_path / "report")]
    for role in ("backbone", "decoder"):
        mpk = tmp_path / f"dfine_n_w16a16_{role}_mpk.tar.gz"
        mpk.touch()
        args += ["--mpk", f"{role}={mpk}"]
    performance_script.main(args)


def test_failed_prediction_stops_before_timing(performance_script, monkeypatch, tmp_path):
    detector_class = MagicMock()
    detector_class.return_value.__enter__.return_value.infer.side_effect = RuntimeError("decoder timed out")
    monkeypatch.setattr(performance_script, "benchmark", MagicMock())

    with pytest.raises(RuntimeError, match="decoder timed out"):
        run_main(performance_script, monkeypatch, tmp_path, detector_class)

    performance_script.benchmark.assert_not_called()


def test_workload_names_the_frame_and_query_count(performance_script, monkeypatch, tmp_path):
    report = MagicMock()
    monkeypatch.setattr(performance_script.model_report, "from_performance", report)
    monkeypatch.setattr(performance_script.pyneat, "BenchmarkReport", types.SimpleNamespace, raising=False)
    throughput = performance_script.Throughput(1000, 60.0, object())

    performance_script.save_report(tmp_path, "coco-2017-val frame.jpg", [0.01, 0.02], throughput, {}, {})

    workload = report.call_args.kwargs["workload"]
    assert workload.startswith("coco-2017-val frame.jpg in a 1280x720 RGB frame")
    assert "top 300 queries on the CPU" in workload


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


def test_forwarding_failure_closes_both_inputs_and_joins_every_stage(performance_script):
    ready = threading.Barrier(3, timeout=2)
    backbone_closed, decoder_closed = threading.Event(), threading.Event()
    finished, closed, error = [], [], ValueError("forwarding")

    def close(name, event):
        closed.append(name)
        event.set()

    runners = (
        types.SimpleNamespace(close_input=lambda: close("backbone", backbone_closed)),
        types.SimpleNamespace(close_input=lambda: close("decoder", decoder_closed)),
    )

    def push_inputs():
        ready.wait()
        assert backbone_closed.wait(2)
        finished.append("push")

    def forward_queries():
        ready.wait()
        raise error

    def pull_outputs():
        ready.wait()
        assert decoder_closed.wait(2)
        finished.append("pull")

    with pytest.raises(ValueError) as caught:
        performance_script.run_together(push_inputs, forward_queries, pull_outputs, runners=runners)
    assert caught.value is error
    assert sorted(finished) == ["pull", "push"]
    assert closed == ["backbone", "decoder"]
    assert not any(
        thread.is_alive() and thread.name in {"push_inputs", "forward_queries", "pull_outputs"}
        for thread in threading.enumerate()
    )
