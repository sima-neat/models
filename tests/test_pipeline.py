"""Tests for the report of a model whose predictions need CPU work."""

import json
import sys
import types
from pathlib import Path

import pytest
from model_report import pipeline

CORE_REPORT = json.loads((Path(__file__).parent / "fixtures/core-benchmark-report.json").read_text(encoding="utf-8"))


class Saved(types.SimpleNamespace):
    def save(self, path):
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


class Board:
    """The clock, telemetry monitor, runner and Model a benchmark uses. A prediction moves the clock."""

    now, predictions, monitoring, closed = 0.0, 0, False, False

    def perf_counter(self):
        return self.now

    def predict(self):
        # Every 25th latency is slow, and the throughput pass runs at its own speed.
        self.now += 1 / 16 if self.monitoring else 1 / 8 if self.predictions % 25 == 0 else 1 / 32
        self.predictions += 1

    def start(self):
        self.monitoring, self.started = True, self.now

    def stop(self):
        self.monitoring = False
        return Saved(**{**CORE_REPORT["telemetry"], "duration_ms": (self.now - self.started) * 1000})

    def close(self):
        self.closed = True

    def benchmark(self, options):
        assert self.closed and options.include_mla_layer_stats and options.include_mla_stage_stats
        return Saved(**CORE_REPORT)

    def execution_plan(self):
        return types.SimpleNamespace(to_json=lambda: "{}")


@pytest.fixture
def board(monkeypatch):
    board = Board()
    pyneat = types.SimpleNamespace(
        TelemetryMonitor=lambda: board,
        BenchmarkReport=Saved,
        BenchmarkOptions=types.SimpleNamespace,
        __version__="0.6.2",
        build_info=dict,
    )
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    monkeypatch.setattr(pipeline, "time", board)
    return board


def test_report_counts_whole_predictions_and_takes_only_mla_stats_from_core(board):
    report = pipeline.benchmark_pipeline(board.predict, board, close=board.close, workload="Both windows")

    # The latency pass needs 1713 predictions to reach 60 s. The throughput pass needs 62.5 s to reach 1000.
    assert board.predictions == 100 + 1713 + 1000
    metrics, telemetry = report.document["metrics"], report.document["telemetry"]
    assert metrics["throughput_fps"] == 16
    assert telemetry["duration_ms"] == 62_500
    assert metrics["avg_power_watts"] == CORE_REPORT["telemetry"]["power_som_watts"]["mean"]
    assert metrics["latency_avg_ms"] == pytest.approx(60_000 / 1713)
    assert [metrics[f"latency_p{percent}_ms"] for percent in (50, 95, 99)] == pytest.approx([31.25, 31.25, 125])

    component = report.document["components"]["model"]
    assert component["mla_layer_stats"] == CORE_REPORT["mla_layer_stats"]
    assert component["mla_stage_stats"] == CORE_REPORT["mla_stage_stats"]


def test_failure_during_throughput_stops_the_monitor_and_closes_the_runners(board):
    def predict():
        if board.monitoring:
            raise RuntimeError("inference failed")
        board.predict()

    with pytest.raises(RuntimeError, match="inference failed"):
        pipeline.benchmark_pipeline(predict, board, close=board.close, workload="Both windows")

    assert board.closed and not board.monitoring
