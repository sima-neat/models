"""Measure how fast a speech recognition model transcribes recordings on a DevKit.

A speech model's performance.py hands its transcriber and the recordings to measure_transcription() and the
result to report(), so every speech model's RTFx and latency mean the same.

A pass transcribes every recording once, one after another, each from fresh model state. RTFx is the seconds of
audio transcribed per second: above 1 is faster than real time. Latency is the time one step takes once its audio
is ready, such as one chunk of a streaming model, and each stage's latency is its share of that time. A
recording's first step also sets the model up, so it counts toward RTFx and not toward the latencies. The passes
run unpaced, as fast as the model allows, with the model loaded and the audio already in memory.

A speech report holds no throughput: the steps of two models hold different amounts of audio, and RTFx is the
rate that compares.

Needs only the Python standard library and PyNeat, so it runs in PyNeat's environment on a DevKit.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import Report, from_performance
from .speech_transcript import STAGES, Step, Transcribe, transcription_steps

WARMUP_PASSES = 2
# The measurement runs at least this many passes and for at least this long, whichever ends later.
MIN_PASSES = 10
MIN_SPAN_SECONDS = 60
# What each pass and each step took, and the last pass's transcript of each recording by file name, saved beside
# the report.
TIMINGS_FILE = "asr-timings.json"
# The metric that reports each stage's mean seconds per step.
STAGE_METRICS = {"features": "feature_latency_ms", "encoder": "encoder_latency_ms", "decoder": "decoder_latency_ms"}


@dataclass(frozen=True)
class MeasuredTranscription:
    """The measured passes of one measure_transcription() call."""

    pass_seconds: list[float]
    # From the start of the first measured pass to the end of the last one.
    span_seconds: float
    # The audio one pass transcribes.
    audio_seconds: float
    # The last pass's transcript of each recording.
    transcripts: list[str]
    # What each recording's first step took, in the order measured.
    first_step_seconds: list[float]
    # What every later step took, in the order measured. The latencies describe these steps.
    step_seconds: list[float]
    # The seconds each of speech_transcript.STAGES took over those later steps together.
    stage_seconds: dict[str, float]
    # What pyneat.TelemetryMonitor recorded over the measured passes.
    telemetry: Any


class ModelWithoutExecutionPlan:
    """Stands in for a component's pyneat.Model in report()'s models when Core can export no execution plan for
    the route the component ran. The report then records the reason in the plan's place."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def execution_plan(self) -> ModelWithoutExecutionPlan:
        return self

    def to_json(self) -> str:
        return json.dumps({"status": "unavailable", "reason": self.reason})


def measure_transcription(transcribe: Transcribe, audio: Sequence[Any], *, sample_rate: int) -> MeasuredTranscription:
    """Time passes over the recordings after WARMUP_PASSES passes that are not timed.

    Args:
        transcribe: The model's transcriber, as speech_transcript describes it.
        audio: Each recording's samples, already in memory.
        sample_rate: The samples one second of audio holds.

    Raises:
        RuntimeError: a transcript holds no visible text.
    """
    import pyneat

    for _ in range(WARMUP_PASSES):
        _transcribe_pass(transcribe, audio)
    monitor = pyneat.TelemetryMonitor()
    pass_seconds = []
    first_steps: list[Step] = []
    later_steps: list[Step] = []
    monitor.start()
    started = time.perf_counter()
    try:
        while len(pass_seconds) < MIN_PASSES or time.perf_counter() - started < MIN_SPAN_SECONDS:
            pass_started = time.perf_counter()
            recordings = _transcribe_pass(transcribe, audio)
            pass_seconds.append(time.perf_counter() - pass_started)
            for steps in recordings:
                first_steps.append(steps[0])
                later_steps.extend(steps[1:])
        span_seconds = time.perf_counter() - started
    finally:
        telemetry = monitor.stop()
    return MeasuredTranscription(
        pass_seconds=pass_seconds,
        span_seconds=span_seconds,
        audio_seconds=sum(len(samples) for samples in audio) / sample_rate,
        transcripts=[steps[-1].text for steps in recordings],
        first_step_seconds=[sum(step.stage_seconds.values()) for step in first_steps],
        step_seconds=[sum(step.stage_seconds.values()) for step in later_steps],
        stage_seconds={stage: sum(step.stage_seconds[stage] for step in later_steps) for stage in STAGES},
        telemetry=telemetry,
    )


def report(
    measured: MeasuredTranscription,
    models: dict[str, Any],
    *,
    recordings: Sequence[str],
    pipeline: str,
    mla_layer_stats: dict[str, dict[str, Any]],
    mla_stage_stats: dict[str, dict[str, Any]],
) -> Report:
    """The performance report of a measured transcription.

    Args:
        measured: What measure_transcription() returned.
        models: Each component's pyneat.Model in execution order, or a ModelWithoutExecutionPlan.
        recordings: Each measured recording's file name, in the order transcribed, for the timings file.
        pipeline: One sentence naming the recordings and what the model runs on them, for the workload line.
        mla_layer_stats: Each component's MLA layer stats, in the shape Core saves them.
        mla_stage_stats: Each component's MLA stage stats, in the shape Core saves them.

    Raises:
        ValueError: the recordings gave fewer than two steps after their first ones, too few for a percentile.
    """
    import pyneat

    steps = len(measured.step_seconds)
    if steps < 2:
        raise ValueError(f"the recordings gave {steps} steps after their first ones: measure longer recordings")
    passes = len(measured.pass_seconds)
    percentiles = statistics.quantiles(measured.step_seconds, n=100, method="inclusive")
    # Core's report carries the latencies. Its throughput stays unset, so the report holds none.
    benchmark = pyneat.BenchmarkReport()
    benchmark.latency_ms = statistics.fmean(measured.step_seconds) * 1000
    benchmark.latency_p50_ms, benchmark.latency_p95_ms, benchmark.latency_p99_ms = (
        percentiles[percent - 1] * 1000 for percent in (50, 95, 99)
    )
    performance = from_performance(
        benchmark,
        models,
        workload=(
            f"{pipeline} One pass transcribes the {len(measured.transcripts)} recordings, "
            f"{measured.audio_seconds:.3f} s of audio, one after another, each from fresh model state. RTFx is "
            "seconds of audio transcribed per second. Latency is the time for one step whose audio is ready, and "
            "the feature, encoder and decoder latencies are its stages. A recording's first step counts toward "
            "RTFx alone. The passes run unpaced with the models loaded and the audio in memory, after warm-up "
            "passes that are not timed"
        ),
        telemetry=measured.telemetry,
        mla_layer_stats=mla_layer_stats,
        mla_stage_stats=mla_stage_stats,
    )
    metrics = performance.document["metrics"]
    metrics["rtfx"] = passes * measured.audio_seconds / measured.span_seconds
    for stage, metric in STAGE_METRICS.items():
        metrics[metric] = measured.stage_seconds[stage] / steps * 1000
    performance.evidence[TIMINGS_FILE] = {
        "audio_seconds": measured.audio_seconds,
        "pass_seconds": measured.pass_seconds,
        "span_seconds": measured.span_seconds,
        "first_step_seconds": measured.first_step_seconds,
        "step_seconds": measured.step_seconds,
        "transcripts": dict(zip(recordings, measured.transcripts, strict=True)),
    }
    return performance


def _transcribe_pass(transcribe: Transcribe, audio: Sequence[Any]) -> list[list[Step]]:
    """Each recording's steps from one pass."""
    recordings = [transcription_steps(transcribe, samples) for samples in audio]
    if not all(steps and steps[-1].text.strip() for steps in recordings):
        raise RuntimeError("a transcript holds no visible text: measure speech, and check that the model runs")
    return recordings
