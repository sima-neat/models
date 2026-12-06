"""Tests for the timed passes and the report every speech model's performance.py shares."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import model_report
import pytest
from jsonschema import Draft202012Validator
from model_report import speech_performance
from model_report.speech_transcript import Step

REPOSITORY = Path(__file__).resolve().parents[1]
SCHEMA = Draft202012Validator(json.loads((REPOSITORY / "schemas/model-report.schema.json").read_text()))
SAMPLE_RATE = 16000
# Three recordings that hold 30 s of audio together.
AUDIO = [[0.0] * (seconds * SAMPLE_RATE) for seconds in (12, 10, 8)]


class Saved(types.SimpleNamespace):
    """A Core result whose save() writes its fields as the JSON Core would."""

    def save(self, path):
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


class Clock:
    """Stands in for the time module: a transcriber moves it, so a test decides how long a pass takes."""

    now = 0.0

    def perf_counter(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(speech_performance, "time", clock)
    return clock


@pytest.fixture
def monitors(monkeypatch, clock):
    """The telemetry monitors a measurement started, each with the clock times it ran from and to."""
    started = []

    class Monitor:
        def start(self):
            self.started = clock.now
            started.append(self)

        def stop(self):
            self.stopped = clock.now
            return Saved()

    pyneat = types.SimpleNamespace(
        TelemetryMonitor=Monitor, BenchmarkReport=Saved, __version__="3.0.0", build_info=lambda: {"version": "3.0.0"}
    )
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    return started


def step(text, features=0.0, encoder=0.0, decoder=0.0):
    return Step(text, {"features": features, "encoder": encoder, "decoder": decoder}, features + encoder + decoder)


def transcriber(clock, seconds_per_recording):
    """Transcribes a recording in two steps: a quarter of its time in the first, and a quarter in each stage of
    the second."""

    def transcribe(audio):
        clock.now += seconds_per_recording
        quarter = seconds_per_recording / 4
        yield step("", features=quarter)
        yield step(f"{len(audio) // SAMPLE_RATE} seconds of speech", quarter, quarter, quarter)

    return transcribe


def test_passes_are_timed_after_the_warm_up_with_telemetry_over_them_alone(clock, monitors, monkeypatch):
    monkeypatch.setattr(speech_performance, "MIN_PASSES", 2)
    monkeypatch.setattr(speech_performance, "MIN_SPAN_SECONDS", 0)

    measured = speech_performance.measure_transcription(transcriber(clock, 5), AUDIO, sample_rate=SAMPLE_RATE)

    # A pass transcribes the three recordings in 15 s. Two warm-up passes run before the two measured ones.
    assert measured.pass_seconds == [15, 15] and measured.span_seconds == 30
    assert measured.audio_seconds == 30
    assert measured.transcripts == ["12 seconds of speech", "10 seconds of speech", "8 seconds of speech"]
    # Each of the six measured recordings gives a first step of 1.25 s and one later step of 3.75 s.
    assert measured.first_step_seconds == [1.25] * 6 and measured.step_seconds == [3.75] * 6
    assert measured.stage_seconds == {"features": 7.5, "encoder": 7.5, "decoder": 7.5}
    (monitor,) = monitors
    assert (monitor.started, monitor.stopped) == (30, 60)


@pytest.mark.parametrize(
    ("seconds_per_recording", "passes"),
    # 15 s passes need 4 to span 60 s; 1.5 s passes span 60 s only after 40, far past the 10 required.
    [(5, 10), (0.5, 40)],
)
def test_the_measurement_runs_until_it_has_enough_passes_and_enough_time(
    clock, monitors, seconds_per_recording, passes
):
    measured = speech_performance.measure_transcription(
        transcriber(clock, seconds_per_recording), AUDIO, sample_rate=SAMPLE_RATE
    )

    assert len(measured.pass_seconds) == passes


def test_first_steps_that_set_nothing_up_count_toward_the_latency(clock, monitors, monkeypatch):
    monkeypatch.setattr(speech_performance, "MIN_PASSES", 2)
    monkeypatch.setattr(speech_performance, "MIN_SPAN_SECONDS", 0)

    def transcribe(audio):
        # One step per recording that takes a tenth of the recording's length and cannot time its stages apart.
        seconds = len(audio) / SAMPLE_RATE / 10
        clock.now += seconds
        yield Step("speech", {}, seconds)

    measured = speech_performance.measure_transcription(
        transcribe, AUDIO, sample_rate=SAMPLE_RATE, first_step_includes_setup=False
    )

    assert measured.first_step_seconds == []
    assert measured.step_seconds == pytest.approx([1.2, 1.0, 0.8] * 2)
    assert measured.stage_seconds == {}
    assert measured.span_seconds == pytest.approx(6)


def test_steps_that_only_partly_time_their_stages_stop_the_measurement(clock, monitors, monkeypatch):
    monkeypatch.setattr(speech_performance, "MIN_PASSES", 1)
    monkeypatch.setattr(speech_performance, "MIN_SPAN_SECONDS", 0)

    def transcribe(audio):
        yield step("")
        yield step("speech", 1, 1, 1)
        yield Step("more speech", {}, 3)

    with pytest.raises(ValueError, match="1 of 2 steps time their stages"):
        speech_performance.measure_transcription(transcribe, AUDIO[:1], sample_rate=SAMPLE_RATE)


def test_a_transcript_without_visible_text_stops_the_measurement(clock, monitors):
    with pytest.raises(RuntimeError, match="no visible text"):
        speech_performance.measure_transcription(
            lambda audio: iter([step(""), step("  ")]), AUDIO, sample_rate=SAMPLE_RATE
        )


def test_a_recording_without_a_step_stops_the_measurement(clock, monitors):
    with pytest.raises(RuntimeError, match="no visible text"):
        speech_performance.measure_transcription(lambda audio: iter([]), AUDIO, sample_rate=SAMPLE_RATE)


def test_telemetry_stops_when_a_measured_pass_fails(clock, monitors, monkeypatch):
    calls = []

    def transcribe(audio):
        calls.append(audio)
        # The warm-up's six recordings pass; the first measured one does not.
        yield step("text" if len(calls) <= 6 else "")

    with pytest.raises(RuntimeError, match="no visible text"):
        speech_performance.measure_transcription(transcribe, AUDIO, sample_rate=SAMPLE_RATE)

    assert [hasattr(monitor, "stopped") for monitor in monitors] == [True]


def measured_transcription(**changes):
    values = {
        "pass_seconds": [1.0, 2.0, 3.0, 4.0, 5.0],
        "span_seconds": 15.0,
        "audio_seconds": 30.0,
        "transcripts": ["first", "second", "third"],
        "first_step_seconds": [0.9, 0.8],
        "step_seconds": [0.1, 0.2, 0.3, 0.4, 0.5],
        "stage_seconds": {"features": 0.25, "encoder": 1.0, "decoder": 0.25},
        "telemetry": Saved(),
    }
    return speech_performance.MeasuredTranscription(**(values | changes))


def test_the_report_gives_rtfx_and_the_latency_of_a_step_with_its_stages(monitors, tmp_path):
    measured = measured_transcription()
    stats = {"model": {"status": "ok", "layers": []}}, {"model": {"status": "ok", "stages": []}}
    plan = {"schema": "sima.neat.execution_plan"}
    model = types.SimpleNamespace(execution_plan=lambda: types.SimpleNamespace(to_json=lambda: json.dumps(plan)))

    report = speech_performance.report(
        measured,
        {"model": model},
        recordings=["1.wav", "2.wav", "3.wav"],
        pipeline="Test recordings through the test pipeline.",
        mla_layer_stats=stats[0],
        mla_stage_stats=stats[1],
    )
    report.save(tmp_path)

    document = json.loads((tmp_path / model_report.REPORT_FILE).read_text(encoding="utf-8"))
    SCHEMA.validate(document)
    metrics = document["metrics"]
    assert metrics["latency_avg_ms"] == pytest.approx(300) and metrics["latency_p50_ms"] == pytest.approx(300)
    # Interpolated between the steps, as NumPy's default percentile is.
    assert metrics["latency_p95_ms"] == pytest.approx(480) and metrics["latency_p99_ms"] == pytest.approx(496)
    # Each stage's mean over the five steps, which together are the 300 ms of a step.
    assert metrics["feature_latency_ms"] == pytest.approx(50) and metrics["decoder_latency_ms"] == pytest.approx(50)
    assert metrics["encoder_latency_ms"] == pytest.approx(200)
    # Five passes over 30 s of audio in 15 s.
    assert metrics["rtfx"] == 10
    # A step is no inference that models share, so a speech report holds no rate or energy per inference.
    assert "throughput_fps" not in metrics and "energy_per_inference_joules" not in metrics
    assert document["workload"].startswith(
        "Test recordings through the test pipeline. One pass transcribes the 3 recordings, 30.000 s of audio,"
    )
    component = document["components"]["model"]
    assert component == {
        "execution_plan": plan,
        "mla_layer_stats": stats[0]["model"],
        "mla_stage_stats": stats[1]["model"],
    }
    timings = json.loads((tmp_path / speech_performance.TIMINGS_FILE).read_text(encoding="utf-8"))
    assert timings == {
        "audio_seconds": 30.0,
        "pass_seconds": [1.0, 2.0, 3.0, 4.0, 5.0],
        "span_seconds": 15.0,
        "first_step_seconds": [0.9, 0.8],
        "step_seconds": [0.1, 0.2, 0.3, 0.4, 0.5],
        "transcripts": {"1.wav": "first", "2.wav": "second", "3.wav": "third"},
    }


def test_a_report_of_whole_steps_holds_no_stage_latency_and_says_what_it_measured(monitors):
    measured = measured_transcription(first_step_seconds=[], stage_seconds={})

    report = speech_performance.report(
        measured,
        {"model": speech_performance.ModelWithoutExecutionPlan("The model runs inside a server")},
        recordings=["1.wav", "2.wav", "3.wav"],
        pipeline="Test recordings.",
        mla_layer_stats={"model": {"status": "not requested", "layers": []}},
        mla_stage_stats={"model": {"status": "not requested", "stages": []}},
    )

    SCHEMA.validate(report.document)
    metrics = report.document["metrics"]
    assert metrics["rtfx"] == 10 and metrics["latency_avg_ms"] == pytest.approx(300)
    assert not set(speech_performance.STAGE_METRICS.values()) & set(metrics)
    workload = report.document["workload"]
    assert "Latency is the time for one step whose audio is ready. The passes run unpaced" in workload
    assert "its stages" not in workload and "first step" not in workload


def test_a_measurement_with_one_step_per_recording_cannot_report_a_latency(monitors):
    with pytest.raises(ValueError, match="measure longer recordings"):
        speech_performance.report(
            measured_transcription(step_seconds=[]),
            {},
            recordings=["1.wav", "2.wav", "3.wav"],
            pipeline="Test recordings.",
            mla_layer_stats={},
            mla_stage_stats={},
        )


def test_each_stage_latency_is_a_metric_the_registry_publishes():
    for metric in speech_performance.STAGE_METRICS.values():
        definition = model_report.METRICS[metric]
        assert (definition["stage"], definition["unit"], definition["direction"]) == ("performance", "ms", "lower")
        assert definition["registry_name"].startswith("model.asr.")


def test_rtfx_is_a_metric_the_registry_publishes():
    rtfx = model_report.METRICS["rtfx"]

    assert (rtfx["stage"], rtfx["direction"], rtfx["registry_name"]) == ("performance", "higher", "model.asr.rtfx")


def test_a_component_without_an_execution_plan_records_the_reason_in_its_place(monitors):
    measured = measured_transcription(transcripts=["text"])
    status = "unavailable: Core cannot profile this route"

    report = speech_performance.report(
        measured,
        {"model": speech_performance.ModelWithoutExecutionPlan("Core exports no plan for this route")},
        recordings=["1.wav"],
        pipeline="Test recordings.",
        mla_layer_stats={"model": {"status": status, "layers": []}},
        mla_stage_stats={"model": {"status": status, "stages": []}},
    )

    SCHEMA.validate(report.document)
    assert report.document["components"]["model"]["execution_plan"] == {
        "status": "unavailable",
        "reason": "Core exports no plan for this route",
    }
