from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

SAMPLE_RATE = 16000
THIRTY_SECONDS = 30 * SAMPLE_RATE
# Where each of a recording's first three audio windows ends at 560 ms chunks: 49 feature frames of 160 samples
# reach sample 7880 with half a 400-sample window, and each later chunk adds 56 frames, 8960 samples.
WINDOW_ENDS = [7880, 16944, 25904]


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_transcribes_faster_than_real_time(performance: dict[str, Any]) -> None:
    metrics = performance["metrics"]
    assert 0 < metrics["real_time_factor"] < 1
    assert metrics["time_to_first_text_ms"] > 0


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    for component_id, item in performance["components"].items():
        layer_stats, stage_stats = item["mla_layer_stats"], item["mla_stage_stats"]
        assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok"), component_id
        assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), component_id
        assert stage_stats["stages"], component_id


def test_performance_records_that_the_graph_route_has_no_execution_plan(performance: dict[str, Any]) -> None:
    assert list(performance["components"]) == ["model"]
    plan = performance["components"]["model"]["execution_plan"]
    assert plan["status"] == "unavailable" and "Graph route" in plan["reason"]


def _runtime_config(model_dir: Path, load_script: Callable[[str], ModuleType]) -> dict[str, Any]:
    """runtime_config.json as surgery.py writes it for the pinned checkpoint and the declared build profile."""
    pytest.importorskip("onnx")
    yaml = pytest.importorskip("yaml")
    surgery = load_script("surgery")
    document = json.loads((model_dir / "tests/fixtures/checkpoint_config.json").read_text(encoding="utf-8"))
    encoder = SimpleNamespace(**document["config"]["encoder_config"])
    config = SimpleNamespace(**{**document["config"], "encoder_config": encoder})
    profiles = yaml.safe_load((model_dir / "model.yaml").read_text(encoding="utf-8"))["build_profiles"]
    (profile,) = profiles.values()
    sizes = surgery.chunk_sizes(profile["components"]["model"]["parameters"], config, document["processor_config"])
    return surgery.runtime_config(sizes, config, document["processor_config"])


def _transcriber(runtime: ModuleType, config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Any:
    """A Transcriber without a DevKit: tensors stay NumPy arrays and the encoder returns marked state outputs."""
    transcriber = runtime.Transcriber.__new__(runtime.Transcriber)
    transcriber.config = config
    transcriber.prompts = {"auto": 101, "en-US": 0}
    transcriber.filters = transcriber.window = transcriber.predictor = transcriber.joiner = None
    transcriber.zero_states = {name: "zero" for name in config["state_feedback"].values()}
    transcriber.zero_states[config["feature_state"]["input"]] = "zero"
    transcriber.tokenizer = SimpleNamespace(decode=lambda tokens, **_: "Hello")
    transcriber.tensor = lambda value: value
    transcriber.calls = []

    def encode(inputs: dict[str, Any]) -> tuple[np.ndarray, dict[str, str]]:
        transcriber.calls.append(dict(inputs))
        outputs = {output: f"{output}@{len(transcriber.calls)}" for output in config["state_feedback"]}
        return np.zeros((1, config["chunk_frames"], config["decoder_hidden_size"]), np.float32), outputs

    transcriber.encode = encode
    monkeypatch.setattr(runtime, "Decoder", lambda *_: SimpleNamespace(tokens=[1], step=lambda encoded: None))
    return transcriber


def test_transcribe_builds_each_call_of_the_560_ms_profile(
    model_dir: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = load_script("benchmark_runtime")
    config = _runtime_config(model_dir, load_script)
    transcriber = _transcriber(runtime, config, monkeypatch)
    windows = []

    def log_mel(
        samples: np.ndarray, filters: Any, window: Any, frontend: dict[str, Any], *, center: bool
    ) -> np.ndarray:
        """Features whose every frame holds its 1-based number, with a few spare frames to cut."""
        windows.append((int(samples[0]), len(samples), center))
        frames = np.arange(1, 61, dtype=np.float32)
        return np.repeat(frames[None, :, None], config["mel_bins"], axis=2)

    monkeypatch.setattr(runtime, "log_mel", log_mel)
    # Each sample holds its own index, so a window shows where it starts.
    audio = np.arange(88000, dtype=np.float32)

    texts = list(transcriber.transcribe(audio, "en-US"))

    first, second, last = transcriber.calls[0], transcriber.calls[1], transcriber.calls[-1]
    assert windows[:3] == [(0, 7880, True), (7584, 9360, False), (16544, 9360, False)]
    assert [start + size for start, size, _ in windows[:3]] == WINDOW_ENDS
    assert texts == ["Hello"] * len(transcriber.calls) and len(transcriber.calls) == len(windows) == 10
    # The first call's 49 frames follow 7 zero frames; a later call carries 56.
    assert first["features"].shape == second["features"].shape == (1, 56, 128)
    assert first["features"][0, :, 0].tolist() == [0] * 7 + list(range(1, 50))
    assert second["features"][0, :, 0].tolist() == list(range(1, 57))
    assert first["subsampling_mask"].shape == (1, 48, 1, 1)
    assert np.flatnonzero(first["subsampling_mask"] == 0).tolist() == [0, 1, 2, 32]
    assert second["subsampling_mask"].all()
    # Seven more key slots hold real frames after each chunk, until all 56 do.
    assert first["attention_bias"].shape == (1, 7, 64, 1)
    hidden_slots = [int((call["attention_bias"][0, 0, :, 0] == -10000).sum()) for call in transcriber.calls]
    assert hidden_slots == [56, 49, 42, 35, 28, 21, 14, 7, 0, 0]
    assert all(
        (call["attention_bias"][0, :, slots:] == 0).all() for call, slots in zip(transcriber.calls, hidden_slots)
    )
    assert first["language_one_hot"].shape == (1, 1, 128) and first["language_one_hot"].argmax() == 0
    # Every state starts at zero, then is the tensor the call before returned.
    assert first["sub0"] == "zero" and first["sub1"] == "zero" and first["b23/conv"] == "zero"
    assert (second["sub1"], second["b00/keys"], second["b23/conv"]) == (
        "sub/next_sub1@1",
        "b00/next_keys@1",
        "b23/next_conv@1",
    )
    assert last["b00/values"] == "b00/next_values@9"
    # The first convolution's state is the previous chunk's last feature frame between 2 and 6 padding values.
    assert second["sub0"].shape == (1, 1, 136, 1)
    assert second["sub0"].ravel().tolist() == [0, 0] + [49] * 128 + [0] * 6
    assert last["sub0"].ravel().tolist() == [0, 0] + [56] * 128 + [0] * 6


def test_transcribe_stops_at_the_window_the_audio_ends_in(
    model_dir: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = load_script("benchmark_runtime")
    config = _runtime_config(model_dir, load_script)
    transcriber = _transcriber(runtime, config, monkeypatch)
    lengths = []

    def log_mel(samples: np.ndarray, *_: Any, **__: Any) -> np.ndarray:
        lengths.append((len(samples), int(np.count_nonzero(samples))))
        return np.ones((1, 60, config["mel_bins"]), np.float32)

    monkeypatch.setattr(runtime, "log_mel", log_mel)

    list(transcriber.transcribe(np.ones(10000, np.float32), "auto"))

    # The second window starts at sample 7584 and holds the 2416 samples left, then zeros.
    assert lengths == [(7880, 7880), (9360, 2416)]
    assert transcriber.calls[0]["language_one_hot"].argmax() == 101
    with pytest.raises(ValueError, match="unknown language prompt 'xx'"):
        list(transcriber.transcribe(np.ones(10000, np.float32), "xx"))


def test_log_mel_matches_a_direct_transform_of_each_frame(
    model_dir: Path, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("scipy")
    runtime = load_script("benchmark_runtime")
    frontend = _runtime_config(model_dir, load_script)["frontend"]
    rng = np.random.default_rng(0)
    audio = rng.normal(size=4000).astype(np.float32)
    filters = rng.uniform(size=(128, 257)).astype(np.float32)
    window = np.hanning(400).astype(np.float32)
    emphasized = np.concatenate((audio[:1], audio[1:] - np.float32(0.97) * audio[:-1])).astype(np.float64)

    def frame(start: int) -> np.ndarray:
        """One 400-sample window from `start`, centered in a 512-point transform."""
        padded = np.zeros(512)
        segment = emphasized[max(start, 0) : start + 400]
        padded[56 + max(-start, 0) : 56 + max(-start, 0) + len(segment)] = (
            segment * window[max(-start, 0) :][: len(segment)]
        )
        return np.log(filters.astype(np.float64) @ np.abs(np.fft.rfft(padded)) ** 2 + 2**-24)

    centered = runtime.log_mel(audio, filters, window, frontend, center=True)
    later = runtime.log_mel(audio, filters, window, frontend, center=False)

    # A centered window's frame t is centered on sample 160 t; another window's frame t starts at 160 t.
    assert centered.shape == (1, 4000 // 160, 128) and later.shape == (1, (4000 - 512) // 160 + 1, 128)
    for index in (0, 1, 24):
        np.testing.assert_allclose(centered[0, index], frame(160 * index - 200), rtol=2e-3, atol=2e-3)
    for index in (0, 21):
        np.testing.assert_allclose(later[0, index], frame(160 * index + 56), rtol=2e-3, atol=2e-3)


def _paced_transcriber(model_dir: Path, load_script: Callable[[str], ModuleType], texts: Any) -> Any:
    """The runtime's own audio windows, with `texts` in place of the model."""
    runtime = load_script("benchmark_runtime")
    transcriber = runtime.Transcriber.__new__(runtime.Transcriber)
    transcriber.config = _runtime_config(model_dir, load_script)
    transcriber.transcribe = texts
    return transcriber


def test_first_text_waits_for_each_chunks_audio_and_skips_empty_text(
    model_dir: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = load_script("performance")

    class Clock:
        now = 0.0

        def perf_counter(self) -> float:
            return self.now

        def sleep(self, seconds: float) -> None:
            assert seconds > 0
            self.now += seconds

    clock = Clock()
    arrivals, closed = [], []

    def texts(audio: np.ndarray, language: str) -> Any:
        assert language == "en-US"
        try:
            for text in ("", "  ", "Hello"):
                arrivals.append(clock.now)
                clock.now += 0.1
                yield text
        finally:
            closed.append(True)

    transcriber = _paced_transcriber(model_dir, load_script, texts)
    monkeypatch.setattr(benchmark, "time", clock)
    audio = np.zeros(THIRTY_SECONDS, np.float32)

    elapsed = benchmark.time_to_first_text(transcriber, audio)

    assert arrivals == pytest.approx([samples / SAMPLE_RATE for samples in WINDOW_ENDS])
    assert elapsed == pytest.approx(WINDOW_ENDS[-1] / SAMPLE_RATE + 0.1)
    assert closed == [True]
    assert benchmark.available_samples(transcriber, 100, len(audio)) == len(audio)


def test_first_text_does_not_wait_again_when_processing_falls_behind(
    model_dir: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = load_script("performance")
    clock = [0.0]
    sleeps = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    def texts(audio: np.ndarray, language: str) -> Any:
        clock[0] += 3
        yield ""
        clock[0] += 3
        yield "Hello"

    transcriber = _paced_transcriber(model_dir, load_script, texts)
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(benchmark.time, "sleep", sleep)

    elapsed = benchmark.time_to_first_text(transcriber, np.zeros(THIRTY_SECONDS))

    assert elapsed == pytest.approx(6 + WINDOW_ENDS[0] / SAMPLE_RATE)
    assert sleeps == [WINDOW_ENDS[0] / SAMPLE_RATE]


def test_unpaced_recording_rejects_no_visible_text(load_script: Callable[[str], ModuleType]) -> None:
    benchmark = load_script("performance")

    def texts(audio: np.ndarray, language: str) -> Any:
        yield ""
        yield "  "

    with pytest.raises(RuntimeError, match="No visible text"):
        benchmark.transcribe_recording(SimpleNamespace(transcribe=texts), np.zeros(THIRTY_SECONDS))


@pytest.mark.parametrize(
    ("case", "message"),
    [("valid", None), ("one second", "use at least 30 s"), ("stereo", "mono PCM16"), ("8 kHz", "16 kHz mono")],
)
def test_load_audio_requires_30_seconds_of_16_khz_mono_speech(
    tmp_path: Path, load_script: Callable[[str], ModuleType], case: str, message: str | None
) -> None:
    pytest.importorskip("scipy")
    import wave

    benchmark = load_script("performance")
    path = tmp_path / "audio.wav"
    channels = 2 if case == "stereo" else 1
    rate = 8000 if case == "8 kHz" else SAMPLE_RATE
    seconds = 1 if case == "one second" else 30
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(seconds * rate * 2 * channels))

    if message is None:
        assert len(benchmark.load_audio(path)) == THIRTY_SECONDS
    else:
        with pytest.raises(ValueError, match=message):
            benchmark.load_audio(path)


def test_dataset_input_is_the_first_30_seconds_in_filename_order(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    wavfile = pytest.importorskip("scipy.io.wavfile")
    benchmark = load_script("performance")
    folder = tmp_path / "audio/test"
    folder.mkdir(parents=True)
    first = np.full(16 * SAMPLE_RATE, 0.125, np.float32)
    second = np.full(20 * SAMPLE_RATE, 0.25, np.float32)
    for name, audio in (("1.wav", first), ("2.wav", second)):
        wavfile.write(folder / name, SAMPLE_RATE, audio)
    # Sentence IDs can repeat, file names cannot, and the TSV lists them in another order.
    rows = [
        '5\t2.wav\t"Second sentence"\tsecond sentence\ts e c\t320000\tFEMALE',
        "5\t1.wav\tFirst sentence\tfirst sentence\tf i r\t256000\tMALE",
    ]
    (tmp_path / "test.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    audio, metadata = benchmark.load_dataset(tmp_path)

    assert np.array_equal(audio, np.concatenate((first, second[: 14 * SAMPLE_RATE])))
    assert [item["id"] for item in metadata["recordings"]] == ["en_us/test/1", "en_us/test/2"]
    assert [item["samples_used"] for item in metadata["recordings"]] == [256000, 224000]
    (tmp_path / "test.tsv").write_text("\n".join(rows).replace("256000", "1"), encoding="utf-8")
    with pytest.raises(ValueError, match="sample count differs"):
        benchmark.load_dataset(tmp_path)


def test_mla_stats_come_from_cores_own_benchmark_of_the_mpk(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = load_script("performance")
    requests = []

    class Model:
        def __init__(self, mpk: str) -> None:
            self.mpk = mpk

        def benchmark(self, options: Any) -> Any:
            requests.append((self.mpk, options.include_mla_layer_stats, options.include_mla_stage_stats))
            layers = [SimpleNamespace(stage_index=1, name="conv", latency_us=40.0)]
            stages = [SimpleNamespace(stage_index=1, latency_us=55.0)]
            return SimpleNamespace(
                mla_layer_stats=SimpleNamespace(status="ok", layers=layers),
                mla_stage_stats=SimpleNamespace(status="ok", stages=stages),
            )

    monkeypatch.setitem(sys.modules, "pyneat", SimpleNamespace(Model=Model, BenchmarkOptions=SimpleNamespace))

    layer_stats, stage_stats = benchmark.mla_stats(Path("encoder_mpk.tar.gz"))

    assert requests == [("encoder_mpk.tar.gz", True, True)]
    assert layer_stats == {"status": "ok", "layers": [{"stage_index": 1, "name": "conv", "latency_us": 40.0}]}
    assert stage_stats == {"status": "ok", "stages": [{"stage_index": 1, "latency_us": 55.0}]}


class _Saved(SimpleNamespace):
    """A Core result whose save() writes its fields as the JSON Core would."""

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(vars(self)), encoding="utf-8")


def test_report_counts_unique_audio_once_and_keeps_paced_trials_apart(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    benchmark = load_script("performance")
    clock = [0.0]
    recording = np.zeros(THIRTY_SECONDS, np.float32)
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(benchmark, "MEASURED_RECORDINGS", 2)
    monkeypatch.setattr(benchmark, "MIN_DURATION_S", 0)
    paced = []

    def first_text(*_: Any) -> float:
        paced.append(True)
        clock[0] += 4.5
        return 4.5

    monkeypatch.setattr(benchmark, "time_to_first_text", first_text)

    class Monitor:
        def start(self) -> None:
            self.started = clock[0]

        def stop(self) -> _Saved:
            # Telemetry covers the two measured streams and neither the warm-up nor the paced trials.
            assert clock[0] - self.started == 30
            return _Saved()

    def texts(audio: np.ndarray, language: str) -> Any:
        assert audio is recording and language == "en-US"
        clock[0] += 15
        yield "Full transcript"

    transcriber = SimpleNamespace(
        transcribe=texts,
        config={"chunk_ms": 560},
        run=SimpleNamespace(json=lambda: json.dumps({"schema": "sima.neat.graph_run"})),
    )
    pyneat = SimpleNamespace(
        TelemetryMonitor=Monitor, BenchmarkReport=_Saved, __version__="0.6.2", build_info=lambda: {"version": "0.6.2"}
    )
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    layer_stats = {"status": "ok", "layers": [{"stage_index": 1, "name": "conv", "latency_us": 40.0}]}
    stage_stats = {"status": "ok", "stages": [{"stage_index": 1, "latency_us": 55.0}]}

    benchmark.benchmark_pipeline(transcriber, recording, {"source": "test"}, tmp_path, layer_stats, stage_stats)

    report = json.loads((tmp_path / "model-report.json").read_text(encoding="utf-8"))
    schema = json.loads((Path(__file__).parents[4] / "schemas/model-report.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(report)
    metrics = report["metrics"]
    # Two 15 s passes over 30 s of audio: half real time, two streams in 30 s.
    assert metrics["real_time_factor"] == 0.5 and metrics["time_to_first_text_ms"] == 4500
    assert metrics["latency_avg_ms"] == 15000 and metrics["throughput_fps"] == pytest.approx(2 / 30)
    assert len(paced) == benchmark.FIRST_TEXT_TRIALS
    component = report["components"]["model"]
    assert component["execution_plan"]["status"] == "unavailable"
    assert (component["mla_layer_stats"], component["mla_stage_stats"]) == (layer_stats, stage_stats)
    assert "en-US language prompt" in report["workload"] and "560 ms cached chunks" in report["workload"]
    timings = json.loads((tmp_path / "asr-timings.json").read_text(encoding="utf-8"))
    assert timings["audio_samples"] == THIRTY_SECONDS and timings["final_transcript"] == "Full transcript"
