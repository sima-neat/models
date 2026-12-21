"""Measure a model whose predictions need CPU work outside its pyneat.Model.

A single-component performance.py passes its complete prediction, such as a detector's infer() on one decoded
frame, to benchmark_pipeline(). A script with several components calls measure() and gives the result to
from_performance() itself. A model that Neat runs from input to result needs neither: use Model.benchmark().

One sample is one finished prediction, however many inferences it takes. Predictions run one after another, so
throughput includes no overlap between frames or between the CPU and the MLA.

Needs only the Python standard library and PyNeat, so it runs in PyNeat's environment on a DevKit.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from typing import Any

from . import Report, from_performance, log

WARMUP_PREDICTIONS = 100
# Each pass measures at least this many predictions and for at least this long, whichever ends later.
MIN_PREDICTIONS = 1_000
MIN_PASS_SECONDS = 60


def benchmark_pipeline(
    predict: Callable[[], object],
    model: Any,
    *,
    close: Callable[[], None],
    workload: str,
    inputs: Sequence[Any] | None = None,
    component: str = "model",
) -> Report:
    """The performance report of a single-component model's complete prediction.

    Args:
        predict: Runs one complete prediction on an input already in memory and returns once it has finished.
        model: The configured pyneat.Model that predict runs.
        close: Releases the runners predict uses. Core then measures the MLA stats with nothing else on the MLA.
        workload: What one prediction covers, ending with what is not timed. The report adds that predictions
            do not overlap.
        component: ID in model.yaml when the model reports each component separately.
        inputs: The tensors Core runs while it collects the MLA stats, for a model that cannot take Core's
            synthetic inputs.
    """
    try:
        benchmark, telemetry = measure(predict)
    finally:
        close()

    mla_stats = _mla_stats(model, inputs)

    return from_performance(
        benchmark,
        {component: model},
        workload=f"One prediction at a time, without overlap: {workload}",
        telemetry=telemetry,
        mla_layer_stats={component: mla_stats["mla_layer_stats"]},
        mla_stage_stats={component: mla_stats["mla_stage_stats"]},
    )


def measure(predict: Callable[[], object]) -> tuple[Any, Any]:
    """The pyneat.BenchmarkReport and pyneat.Telemetry of predict, after a warm-up that is not timed.

    The first pass gives the latencies. The second gives the throughput, with telemetry over that pass alone.
    """
    import pyneat

    for _ in range(WARMUP_PREDICTIONS):
        predict()

    latencies, _ = _timed_pass(predict)

    monitor = pyneat.TelemetryMonitor()
    monitor.start()
    try:
        predictions, seconds = _timed_pass(predict)
    finally:
        telemetry = monitor.stop()

    percentiles = statistics.quantiles(latencies, n=100, method="inclusive")
    benchmark = pyneat.BenchmarkReport()
    benchmark.latency_ms = statistics.fmean(latencies) * 1000
    benchmark.latency_p50_ms = percentiles[49] * 1000
    benchmark.latency_p95_ms = percentiles[94] * 1000
    benchmark.latency_p99_ms = percentiles[98] * 1000
    benchmark.fps = len(predictions) / seconds
    benchmark.throughput_samples = len(predictions)
    benchmark.throughput_duration_ms = seconds * 1000

    log(
        f"{benchmark.fps:.1f} predictions/s over {len(predictions)} predictions in {seconds:.1f} s; "
        f"latency {benchmark.latency_ms:.2f} ms over {len(latencies)} predictions"
    )

    return benchmark, telemetry


def _timed_pass(predict: Callable[[], object]) -> tuple[list[float], float]:
    """The seconds each prediction took, and the seconds from the first one's start to the last one's end."""
    prediction_seconds: list[float] = []
    pass_seconds = 0.0
    pass_started = time.perf_counter()

    while len(prediction_seconds) < MIN_PREDICTIONS or pass_seconds < MIN_PASS_SECONDS:
        started = time.perf_counter()
        predict()
        finished = time.perf_counter()

        prediction_seconds.append(finished - started)
        pass_seconds = finished - pass_started

    return prediction_seconds, pass_seconds


def _mla_stats(model: Any, inputs: Sequence[Any] | None) -> dict[str, Any]:
    """The model's component entry from a Core benchmark run only for its MLA layer and stage stats."""
    import pyneat

    options = pyneat.BenchmarkOptions()
    # Core profiles the MLA after its timed passes, and nothing reads those passes here.
    options.num_samples = 1
    options.min_duration_ms = 0
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    if inputs is not None:
        options.inputs = list(inputs)

    log("collecting the MLA layer and stage stats")
    report = from_performance(model.benchmark(options), {"model": model}, workload="MLA stats")

    return report.document["components"]["model"]
