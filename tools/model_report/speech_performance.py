"""Measure how fast a speech recognition model transcribes recordings on a DevKit.

A speech model's performance.py hands its transcriber and the recordings to measure_transcription() and the
result to report(), so every speech model's latency, throughput and RTFx mean the same.

A pass transcribes every recording once, one after another, each from fresh model state. Latency is the time one
pass takes, throughput is passes per second, and RTFx is the seconds of audio transcribed per second: above 1 is
faster than real time. The passes run unpaced, as fast as the model allows, with the model loaded and the audio
already in memory.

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
from .speech_transcript import Transcribe, final_transcript

WARMUP_PASSES = 2
# The measurement runs at least this many passes and for at least this long, whichever ends later.
MIN_PASSES = 10
MIN_SPAN_SECONDS = 60
# What each pass took and the last pass's transcript of each recording by file name, saved beside the report.
TIMINGS_FILE = "asr-timings.json"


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
    monitor.start()
    started = time.perf_counter()
    try:
        while len(pass_seconds) < MIN_PASSES or time.perf_counter() - started < MIN_SPAN_SECONDS:
            pass_started = time.perf_counter()
            transcripts = _transcribe_pass(transcribe, audio)
            pass_seconds.append(time.perf_counter() - pass_started)
        span_seconds = time.perf_counter() - started
    finally:
        telemetry = monitor.stop()
    return MeasuredTranscription(
        pass_seconds=pass_seconds,
        span_seconds=span_seconds,
        audio_seconds=sum(len(samples) for samples in audio) / sample_rate,
        transcripts=transcripts,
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
    """
    import pyneat

    passes = len(measured.pass_seconds)
    percentiles = statistics.quantiles(measured.pass_seconds, n=100, method="inclusive")
    benchmark = pyneat.BenchmarkReport()
    benchmark.latency_ms = statistics.fmean(measured.pass_seconds) * 1000
    benchmark.latency_p50_ms, benchmark.latency_p95_ms, benchmark.latency_p99_ms = (
        percentiles[percent - 1] * 1000 for percent in (50, 95, 99)
    )
    benchmark.fps = passes / measured.span_seconds
    benchmark.throughput_duration_ms = measured.span_seconds * 1000
    benchmark.throughput_samples = passes
    performance = from_performance(
        benchmark,
        models,
        workload=(
            f"{pipeline} One pass transcribes the {len(measured.transcripts)} recordings, "
            f"{measured.audio_seconds:.3f} s of audio, one after another, each from fresh model state. Latency is "
            "the time for one pass, throughput is passes per second, and RTFx is seconds of audio transcribed per "
            "second. The passes run unpaced with the models loaded and the audio in memory, after warm-up passes "
            "that are not timed"
        ),
        telemetry=measured.telemetry,
        mla_layer_stats=mla_layer_stats,
        mla_stage_stats=mla_stage_stats,
    )
    performance.document["metrics"]["rtfx"] = passes * measured.audio_seconds / measured.span_seconds
    performance.evidence[TIMINGS_FILE] = {
        "audio_seconds": measured.audio_seconds,
        "pass_seconds": measured.pass_seconds,
        "span_seconds": measured.span_seconds,
        "transcripts": dict(zip(recordings, measured.transcripts, strict=True)),
    }
    return performance


def _transcribe_pass(transcribe: Transcribe, audio: Sequence[Any]) -> list[str]:
    """Each recording's transcript from one pass."""
    transcripts = [final_transcript(transcribe, samples) for samples in audio]
    if not all(transcript.strip() for transcript in transcripts):
        raise RuntimeError("a transcript holds no visible text: measure speech, and check that the model runs")
    return transcripts
