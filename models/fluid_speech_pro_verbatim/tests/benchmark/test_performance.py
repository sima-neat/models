"""Stage timing, inference.py's streaming state and CLI, and the published performance report."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls
from model_report import speech_timing, speech_transcript

MODEL_ID = "fluid_speech_pro_verbatim"
CLASS_NAME = "FluidSpeechProVerbatim"
SAMPLE_RATE_HZ = 16_000
MPK = f"{MODEL_ID}_w8a16_mpk.tar.gz"
ASSETS = (
    "runtime_config.json",
    "processor_config.json",
    "frontend.npz",
    "tokenizer.json",
    "predictor_cpu_int8.onnx",
    "joiner_cpu_int8.onnx",
)


def runtime_config(load_script: Callable[[str], ModuleType]) -> dict[str, Any]:
    """runtime_config.json as surgery.py writes it for the conversion's window."""
    surgery = load_script("surgery")
    config = SimpleNamespace(
        decoder_hidden_size=640,
        num_decoder_layers=2,
        vocab_size=8193,
        durations=[0, 1, 2, 3, 4],
        blank_token_id=8192,
        max_symbols_per_step=10,
    )
    return surgery.runtime_config(SimpleNamespace(config=config), surgery.WINDOW)


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_transcribes_faster_than_real_time(performance: dict[str, Any]) -> None:
    assert performance["metrics"]["rtfx"] > 1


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


@pytest.fixture
def counting_transcriber(load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch) -> Any:
    """A transcriber whose text holds one "a" per window its recording has decoded, and that counts encoder calls."""
    inference = load_script("inference")
    model = getattr(inference, CLASS_NAME)

    def decoder(*_: Any) -> SimpleNamespace:
        tokens = []
        return SimpleNamespace(tokens=tokens, step=lambda encoded: tokens.append(1))

    monkeypatch.setattr(inference, "_Decoder", decoder)
    monkeypatch.setattr(model, "log_mel", staticmethod(lambda audio, frontend: np.ones((1, len(audio) // 160, 128))))
    transcriber = model.__new__(model)
    transcriber.config, transcriber.frontend = runtime_config(load_script), None
    transcriber.predictor = transcriber.joiner = None
    transcriber.runner = None
    transcriber.tokenizer = SimpleNamespace(decode=lambda tokens, **_: "a" * len(tokens))
    transcriber.encoder_calls = 0

    def encode(inputs: dict[str, np.ndarray]) -> np.ndarray:
        transcriber.encoder_calls += 1
        return np.zeros((1, 175, 640), np.float32)

    transcriber.encode = encode
    return transcriber


def test_stage_marks_fall_after_the_features_and_after_the_encoder_call(
    counting_transcriber: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    transcriber = counting_transcriber
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(speech_transcript, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    model = type(transcriber)
    features = model.log_mel
    encode = transcriber.encode

    def timed_features(audio: np.ndarray, frontend: Any) -> np.ndarray:
        clock.now += 1
        return features(audio, frontend)

    def timed_encode(inputs: dict[str, np.ndarray]) -> np.ndarray:
        clock.now += 2
        return encode(inputs)

    def decode(tokens: list[int], *, skip_special_tokens: bool) -> str:
        clock.now += 3
        return "Hello"

    monkeypatch.setattr(model, "log_mel", staticmethod(timed_features))
    transcriber.encode = timed_encode
    transcriber.tokenizer.decode = decode

    steps = list(speech_timing.timed_transcribe(transcriber.transcribe)(np.ones(40000, np.float32)))

    assert steps == [speech_transcript.Step("Hello", {"features": 1, "encoder": 2, "decoder": 3}, 6)] * 2


def test_manual_windows_carry_state_like_transcribe_and_a_new_recording_starts_fresh(counting_transcriber: Any) -> None:
    transcriber = counting_transcriber
    audio = np.ones(40000, np.float32)
    first, second = transcriber.audio_windows(audio)

    state = transcriber.new_state()
    manual = [transcriber.infer(first, state), transcriber.infer(second, state)]

    assert manual == list(transcriber.transcribe(audio)) == list(transcriber.transcribe(audio)) == ["a", "aa"]


def test_cli_transcribes_a_pcm_file_and_prints_only_the_final_text(
    load_script: Callable[[str], ModuleType],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import wave

    package = tmp_path / "package"
    (package / "model").mkdir(parents=True)
    (package / MPK).touch()
    for name in ASSETS:
        (package / "model" / name).write_text("{}")
    audio = tmp_path / "audio.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE_HZ, 0, "NONE", "not compressed"))
        # Full-scale negative, zero and half.
        stream.writeframes(np.array([-32768, 0, 16384], dtype="<i2").tobytes())
    inference = load_script("inference")
    model = getattr(inference, CLASS_NAME)
    pyneat = Mock()
    config = {"inputs": [{"name": "features"}], "outputs": [{"name": "encoded", "shape": [1, 2, 3]}]}
    monkeypatch.setattr(inference, "pyneat", pyneat)
    monkeypatch.setattr(model, "_load_assets", Mock(return_value=(config, {}, None)))
    monkeypatch.setattr(model, "_load_cpu_decoder", staticmethod(lambda path: (None, None)))

    def transcribe(self: Any, samples: np.ndarray) -> Iterator[str]:
        np.testing.assert_array_equal(samples, np.array([-1, 0, 0.5], np.float32))
        yield "Hello"
        yield "Hello world"

    monkeypatch.setattr(model, "transcribe", transcribe)

    assert inference.main(["--model-package-dir", str(package), "--audio", str(audio)]) == 0

    model._load_assets.assert_called_once_with(package / "model")
    pyneat.Model.assert_called_once_with(str(package / MPK))
    assert capsys.readouterr().out == "Hello world\n"


def test_mla_stats_profile_the_transcribers_model_on_its_first_window_after_the_runner_closes(
    load_script: Callable[[str], ModuleType], speech_measurement_clock: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark, inference = load_script("performance"), load_script("inference")
    model = getattr(inference, CLASS_NAME)
    encoder_calls, open_runners, profiled = [], [], []

    class Runner:
        def run(self, tensors: list[np.ndarray], timeout_ms: int) -> list[Any]:
            speech_measurement_clock.now += 1
            encoder_calls.append(tensors)
            return [SimpleNamespace(to_numpy=lambda copy: np.zeros((1, 175, 640), np.float32))]

        def close(self) -> None:
            open_runners.remove(self)

    class Encoder:
        def build(self, tensors: list[np.ndarray], run_options: Any) -> Runner:
            open_runners.append(Runner())
            return open_runners[-1]

        def benchmark(self, options: Any) -> SimpleNamespace:
            assert encoder_calls and not open_runners
            profiled.append(options)
            return SimpleNamespace(
                mla_layer_stats=SimpleNamespace(
                    status="ok", layers=[SimpleNamespace(stage_index=0, name="conv", latency_us=2.0)]
                ),
                mla_stage_stats=SimpleNamespace(status="ok", stages=[SimpleNamespace(stage_index=0, latency_us=3.0)]),
            )

        def execution_plan(self) -> SimpleNamespace:
            return SimpleNamespace(to_json=lambda: "{}")

    device = Mock()
    device.Tensor.from_numpy = lambda array, **_: array.copy()
    monkeypatch.setattr(inference, "pyneat", device)
    # performance.py may only set options: a script that loads a Model of its own fails here.
    monkeypatch.setattr(benchmark, "pyneat", SimpleNamespace(BenchmarkOptions=SimpleNamespace))
    decoder = SimpleNamespace(tokens=[1], step=lambda encoded: None)
    monkeypatch.setattr(inference, "_Decoder", lambda *_: decoder)
    # Features that differ from window to window, so another window's tensors cannot pass for the first one's.
    monkeypatch.setattr(
        model, "log_mel", staticmethod(lambda audio, _: np.tile(audio[::160, None], (1, 128)).astype(np.float32)[None])
    )
    transcriber = model.__new__(model)
    transcriber.config, transcriber.frontend = runtime_config(load_script), None
    transcriber.predictor = transcriber.joiner = transcriber.runner = None
    transcriber.tokenizer = SimpleNamespace(decode=lambda tokens, **_: "Hello")
    transcriber.model = Encoder()
    audio = [np.arange(start, start + 5 * SAMPLE_RATE_HZ, dtype=np.float32) for start in (1, 1_000_000)]
    recordings = [SimpleNamespace(filename=name) for name in ("1.wav", "2.wav")]

    report = benchmark.benchmark(transcriber, recordings, audio).document

    (options,) = profiled
    assert options.include_mla_layer_stats and options.include_mla_stage_stats
    assert [tensor.shape for tensor in options.inputs] == [
        tuple(port["shape"]) for port in transcriber.config["inputs"]
    ]
    for given, inferred, second_window in zip(options.inputs, encoder_calls[0], encoder_calls[1], strict=True):
        np.testing.assert_array_equal(given, inferred)
        assert not np.array_equal(given, second_window)
    component = report["components"]["model"]
    assert component["mla_layer_stats"] == {
        "status": "ok",
        "layers": [{"stage_index": 0, "name": "conv", "latency_us": 2.0}],
    }
    assert component["mla_stage_stats"] == {"status": "ok", "stages": [{"stage_index": 0, "latency_us": 3.0}]}
    # Three windows of one second for each 5 s recording. Core's own latency and rate stay out of the report.
    assert report["metrics"]["rtfx"] == pytest.approx(5 / 3)
    assert "throughput_fps" not in report["metrics"]
    assert "Not timed: reading the WAV files" in report["workload"]
