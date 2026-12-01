"""performance.py's recording, pacing and report, and the published performance report."""

from __future__ import annotations

import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

# The window of the w8a16 build profile, as runtime_config.json gives it.
CONFIG = {"sample_rate": 16000, "left_seconds": 10, "chunk_seconds": 2, "right_seconds": 2}
RECORDING = np.zeros(480000, np.float32)


def write_wav(path: Path, channels: int, seconds: int) -> Path:
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(seconds * 16000 * 2 * channels))
    return path


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_transcribes_faster_than_real_time(performance: dict[str, Any]) -> None:
    metrics = performance["metrics"]
    assert 0 < metrics["real_time_factor"] < 1
    assert metrics["time_to_first_text_ms"] > 0


def test_performance_records_the_execution_plan_the_browser_draws(performance: dict[str, Any]) -> None:
    assert list(performance["components"]) == ["model"]
    plan = performance["components"]["model"]["execution_plan"]
    assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
    assert plan["nodes"] and plan["edges"]


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    component = performance["components"]["model"]
    layer_stats, stage_stats = component["mla_layer_stats"], component["mla_stage_stats"]
    assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok")
    assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"])
    assert stage_stats["stages"]


def test_first_text_waits_for_each_windows_audio_and_skips_empty_text(load_script, monkeypatch):
    benchmark = load_script("performance")
    arrivals, closed = [], []

    class Clock:
        now = 0.0

        def perf_counter(self):
            return self.now

        def sleep(self, seconds):
            assert seconds > 0
            self.now += seconds

    clock = Clock()

    class Transcriber:
        config = CONFIG

        def transcribe(self, audio):
            try:
                for text in ("", "  ", "Hello"):
                    arrivals.append(clock.now)
                    clock.now += 0.1
                    yield text
            finally:
                closed.append(True)

    monkeypatch.setattr(benchmark, "time", clock)

    elapsed = benchmark.time_to_first_text(Transcriber(), RECORDING)

    # A window is ready when its 2 s of new audio and 2 s of lookahead have arrived.
    assert arrivals == pytest.approx([4.0, 6.0, 8.0])
    assert elapsed == pytest.approx(8.1)
    assert closed == [True]


def test_first_text_does_not_wait_again_when_processing_falls_behind(load_script, monkeypatch):
    benchmark = load_script("performance")
    clock = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    class Transcriber:
        config = CONFIG

        def transcribe(self, audio):
            clock[0] += 3
            yield ""
            clock[0] += 3
            yield "Hello"

    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(benchmark.time, "sleep", sleep)

    elapsed = benchmark.time_to_first_text(Transcriber(), RECORDING)

    assert elapsed == pytest.approx(10)
    assert sleeps == [4]


def test_unpaced_recording_rejects_a_transcript_without_visible_text(load_script):
    benchmark = load_script("performance")

    class Transcriber:
        def transcribe(self, audio):
            yield ""
            yield "  "

    with pytest.raises(RuntimeError, match="no visible text"):
        benchmark.transcribe_recording(Transcriber(), RECORDING)


@pytest.mark.parametrize(
    ("channels", "seconds", "error"),
    [(1, 30, None), (1, 1, "at least 30 seconds"), (2, 30, "mono PCM16")],
)
def test_load_audio_accepts_only_thirty_seconds_of_mono_audio(load_script, tmp_path, channels, seconds, error):
    pytest.importorskip("scipy")
    benchmark = load_script("performance")
    path = write_wav(tmp_path / "audio.wav", channels, seconds)

    if error is None:
        assert len(benchmark.load_audio(path)) == 480000
    else:
        with pytest.raises(ValueError, match=error):
            benchmark.load_audio(path)


def test_dataset_recording_joins_fleurs_in_filename_order(load_script, tmp_path):
    wavfile = pytest.importorskip("scipy.io.wavfile")
    benchmark = load_script("performance")
    folder = tmp_path / "audio/test"
    folder.mkdir(parents=True)
    first = np.full(16 * 16000, 0.125, np.float32)
    second = np.full(20 * 16000, 0.25, np.float32)
    for name, audio in (("1.wav", first), ("2.wav", second)):
        wavfile.write(folder / name, 16000, audio)
    # FLEURS repeats a sentence ID across speakers, so only the file name orders the rows.
    rows = [
        '5\t2.wav\t"Second sentence"\tsecond sentence\ts e c\t320000\tFEMALE',
        "5\t1.wav\tFirst sentence\tfirst sentence\tf i r\t256000\tMALE",
    ]
    (tmp_path / "test.tsv").write_text("\n".join(rows) + "\n")

    audio, metadata = benchmark.load_dataset(tmp_path)

    assert np.array_equal(audio, np.concatenate((first, second[: 14 * 16000])))
    assert [item["id"] for item in metadata["recordings"]] == ["en_us/test/1", "en_us/test/2"]
    assert [item["samples_used"] for item in metadata["recordings"]] == [256000, 224000]


def test_dataset_recording_rejects_a_sample_count_the_tsv_does_not_give(load_script, tmp_path):
    wavfile = pytest.importorskip("scipy.io.wavfile")
    benchmark = load_script("performance")
    folder = tmp_path / "audio/test"
    folder.mkdir(parents=True)
    wavfile.write(folder / "1.wav", 16000, np.zeros(16000, np.float32))
    (tmp_path / "test.tsv").write_text("5\t1.wav\tFirst\tfirst\tf\t1\tMALE\n")

    with pytest.raises(ValueError, match="sample count differs"):
        benchmark.load_dataset(tmp_path)


def test_report_counts_each_second_of_audio_once_and_keeps_cores_mla_stats(load_script, monkeypatch, tmp_path):
    benchmark = load_script("performance")
    clock = [0.0]
    paced = []
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(benchmark, "MEASURED_RECORDINGS", 2)
    monkeypatch.setattr(benchmark, "MIN_DURATION_S", 0)

    def first_text(*_):
        paced.append(True)
        clock[0] += 4.5
        return 4.5

    class Monitor:
        def start(self):
            self.started = clock[0]

        def stop(self):
            assert clock[0] - self.started == 30
            return "unpaced telemetry"

    class Transcriber:
        model = "encoder"
        config = CONFIG

        def transcribe(self, audio):
            assert audio is RECORDING
            # 15 s for 30 s of audio, however many overlapping windows the encoder ran.
            clock[0] += 15
            yield "Full transcript"

    report = SimpleNamespace(document={"metrics": {}}, evidence={}, save=lambda _: None)
    received = {}

    def from_performance(core, models, **arguments):
        received.update(arguments, core=core, models=models)
        return report

    monkeypatch.setattr(benchmark, "time_to_first_text", first_text)
    pyneat = SimpleNamespace(TelemetryMonitor=Monitor, BenchmarkReport=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    monkeypatch.setattr(benchmark.model_report, "from_performance", from_performance)
    stats = ({"status": "ok", "layers": [{"latency_us": 1}]}, {"status": "ok", "stages": [{"latency_us": 2}]})

    benchmark.benchmark_pipeline(Transcriber(), RECORDING, {"source": "test"}, stats, tmp_path)

    core = received["core"]
    assert (core.latency_ms, core.throughput_samples, core.throughput_duration_ms) == (15000, 2, 30000)
    assert core.fps == pytest.approx(2 / 30)
    assert received["models"] == {"model": "encoder"}
    assert received["telemetry"] == "unpaced telemetry"
    assert (received["mla_layer_stats"], received["mla_stage_stats"]) == ({"model": stats[0]}, {"model": stats[1]})
    assert "14 s windows (10 s past + 2 s new + 2 s lookahead)" in received["workload"]
    assert report.document["metrics"] == {"real_time_factor": 0.5, "time_to_first_text_ms": 4500}
    assert len(paced) == benchmark.FIRST_TEXT_TRIALS
    assert report.evidence["asr-timings.json"]["audio_samples"] == 480000


def test_mla_stats_keep_cores_layers_and_stages(load_script, monkeypatch):
    benchmark = load_script("performance")
    requested = []
    core_report = SimpleNamespace(
        mla_layer_stats=SimpleNamespace(
            status="ok", layers=[SimpleNamespace(stage_index=1, name="conv", latency_us=7.0)]
        ),
        mla_stage_stats=SimpleNamespace(status="ok", stages=[SimpleNamespace(stage_index=1, latency_us=9.0)]),
    )

    class Model:
        def __init__(self, path):
            self.path = path

        def benchmark(self, options):
            requested.append((self.path, options.include_mla_layer_stats, options.include_mla_stage_stats))
            return core_report

    monkeypatch.setitem(sys.modules, "pyneat", SimpleNamespace(BenchmarkOptions=SimpleNamespace, Model=Model))

    layer_stats, stage_stats = benchmark.mla_stats(Path("encoder_mpk.tar.gz"))

    assert requested == [("encoder_mpk.tar.gz", True, True)]
    assert layer_stats == {"status": "ok", "layers": [{"stage_index": 1, "name": "conv", "latency_us": 7.0}]}
    assert stage_stats == {"status": "ok", "stages": [{"stage_index": 1, "latency_us": 9.0}]}
