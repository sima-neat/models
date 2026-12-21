from __future__ import annotations

import functools
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls
from model_report import speech_timing, speech_transcript

SAMPLE_RATE_HZ = 16_000
# Where each of a recording's first three audio windows ends at 80 ms chunks: 1 feature frame reaches sample 200
# with half a 400-sample window, and each later chunk adds 8 frames of 160 samples, 1280 samples.
WINDOW_ENDS = [200, 1584, 2864]
# The second window starts this many samples before the recording: its first frame at sample 160 less half a
# 512-point transform.
SECOND_WINDOW_LEADING_ZEROS = 96


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_transcribes_faster_than_real_time(performance: dict[str, Any]) -> None:
    assert performance["metrics"]["rtfx"] > 1


def test_performance_records_why_it_holds_no_mla_stats(performance: dict[str, Any]) -> None:
    for component_id, item in performance["components"].items():
        layer_stats, stage_stats = item["mla_layer_stats"], item["mla_stage_stats"]
        assert layer_stats["status"].startswith("unavailable") and not layer_stats["layers"], component_id
        assert stage_stats["status"].startswith("unavailable") and not stage_stats["stages"], component_id


def test_performance_records_that_the_graph_route_has_no_execution_plan(performance: dict[str, Any]) -> None:
    assert list(performance["components"]) == ["model"]
    plan = performance["components"]["model"]["execution_plan"]
    assert plan["status"] == "unavailable" and "Graph route" in plan["reason"]


def _runtime_config(model_dir: Path, load_script: Callable[[str], ModuleType]) -> dict[str, Any]:
    """Build runtime_config.json as surgery.py writes it for the pinned checkpoint and chunk profile."""
    pytest.importorskip("onnx")
    surgery = load_script("surgery")
    document = json.loads((model_dir / "tests/fixtures/checkpoint_config.json").read_text(encoding="utf-8"))
    encoder = SimpleNamespace(**document["config"]["encoder_config"])
    config = SimpleNamespace(**{**document["config"], "encoder_config": encoder})
    processor_config = document["processor_config"]
    sizes = surgery.chunk_sizes(surgery.CHUNK_PROFILE, config, processor_config)
    return surgery.runtime_config(sizes, config, processor_config)


def _fake_transcriber(inference: ModuleType, config: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Any:
    """Build the inference class without a DevKit: tensors stay NumPy arrays and the encoder records each call."""
    model_cls = inference.Nemotron_3_5_AsrStreaming_0_6b_80ms
    transcriber = model_cls.__new__(model_cls)
    transcriber.config = config
    transcriber.prompts = {"auto": 101, "en-US": 0}
    transcriber.run = transcriber._active_state = None
    transcriber.filters = transcriber.window = transcriber.predictor = transcriber.joiner = None
    transcriber.zero_states = {name: "zero" for name in config["state_feedback"].values()}
    transcriber.zero_states[config["feature_state"]["input"]] = "zero"
    transcriber.tokenizer = SimpleNamespace(decode=lambda tokens, **_: "Hello")
    transcriber.tensor = lambda value: value
    transcriber.log_mel = lambda *args, center: np.ones((1, 8, 128), np.float32)
    transcriber.calls = []

    def encode(inputs: dict[str, Any]) -> tuple[Any, dict[str, str]]:
        transcriber.calls.append(dict(inputs))
        outputs = {output: f"{output}@{len(transcriber.calls)}" for output in config["state_feedback"]}
        return np.zeros((1, config["chunk_frames"], config["decoder_hidden_size"]), np.float32), outputs

    transcriber.encode = encode
    monkeypatch.setattr(inference, "_Decoder", lambda *_: SimpleNamespace(tokens=[1], step=lambda encoded: None))
    return transcriber


def test_transcribe_builds_each_call_of_the_80_ms_profile(
    model_dir: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    inference = load_script("inference")
    config = _runtime_config(model_dir, load_script)
    transcriber = _fake_transcriber(inference, config, monkeypatch)
    windows = []

    def log_mel(
        samples: np.ndarray, filters: Any, window: Any, frontend: dict[str, Any], *, center: bool
    ) -> np.ndarray:
        """Features whose every frame holds its 1-based number, with a few spare frames to cut."""
        # Zeros before the first audio sample stand for samples before the recording.
        first_audio = int(np.flatnonzero(samples)[0])
        windows.append((int(samples[first_audio]) - 1 - first_audio, len(samples), center))
        frames = np.arange(1, 61, dtype=np.float32)
        return np.repeat(frames[None, :, None], config["mel_bins"], axis=2)

    monkeypatch.setattr(transcriber, "log_mel", log_mel)
    # Each sample holds its own index plus 1, so a window shows where it starts and 0 marks padding.
    audio = np.arange(1, 88001, dtype=np.float32)

    texts = list(transcriber.transcribe(audio, language="en-US"))

    first, second, last = transcriber.calls[0], transcriber.calls[1], transcriber.calls[-1]
    assert windows[:3] == [(0, 200, True), (-96, 1680, False), (1184, 1680, False)]
    assert [start + size for start, size, _ in windows[:3]] == WINDOW_ENDS
    assert texts == ["Hello"] * len(transcriber.calls) and len(transcriber.calls) == len(windows) == 70
    # The first call's single frame follows 7 zero frames. Later calls carry 8 frames.
    assert first["features"].shape == second["features"].shape == (1, 8, 128)
    assert first["features"][0, :, 0].tolist() == [0] * 7 + [1]
    assert second["features"][0, :, 0].tolist() == list(range(1, 9))
    assert first["subsampling_mask"].shape == (1, 48, 1, 1)
    assert np.flatnonzero(first["subsampling_mask"] == 0).tolist() == [0, 1, 2, 32]
    assert second["subsampling_mask"].all()
    # One more key slot holds a real frame after each chunk, until all 56 do.
    assert first["attention_bias"].shape == (1, 1, 64, 1)
    hidden_slots = [int((call["attention_bias"][0, 0, :, 0] == -10000).sum()) for call in transcriber.calls]
    assert hidden_slots == [56 - index for index in range(57)] + [0] * 13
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
    assert last["b00/values"] == "b00/next_values@69"
    # The first convolution's state is the previous chunk's last feature frame between 2 and 6 padding values.
    assert second["sub0"].shape == (1, 1, 136, 1)
    assert second["sub0"].ravel().tolist() == [0, 0] + [1] * 128 + [0] * 6
    assert last["sub0"].ravel().tolist() == [0, 0] + [8] * 128 + [0] * 6


def test_transcribe_stops_at_the_window_the_audio_ends_in(
    model_dir: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    inference = load_script("inference")
    config = _runtime_config(model_dir, load_script)
    transcriber = _fake_transcriber(inference, config, monkeypatch)
    lengths = []

    def log_mel(samples: np.ndarray, *_: Any, **__: Any) -> np.ndarray:
        lengths.append((len(samples), int(np.count_nonzero(samples))))
        return np.ones((1, 60, config["mel_bins"]), np.float32)

    monkeypatch.setattr(transcriber, "log_mel", log_mel)

    list(transcriber.transcribe(np.ones(2000, np.float32), language="en-US"))

    # The second window starts with 96 zeros. The third starts at sample 1184 and holds the 816
    # remaining samples followed by zeros.
    assert lengths == [(200, 200), (1680, 1584), (1680, 816)]


def test_transcribe_pads_the_second_window_with_zeros_before_the_recording(
    model_dir: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    inference = load_script("inference")
    config = _runtime_config(model_dir, load_script)
    transcriber = _fake_transcriber(inference, config, monkeypatch)
    windows = []

    def log_mel(samples: np.ndarray, *_: Any, **__: Any) -> np.ndarray:
        windows.append(samples)
        return np.ones((1, 60, config["mel_bins"]), np.float32)

    monkeypatch.setattr(transcriber, "log_mel", log_mel)
    audio = np.arange(1, 4001, dtype=np.float32)

    list(transcriber.transcribe(audio, language="en-US"))

    # A slice from a negative start would read the recording's end, or nothing, in place of these zeros.
    second = windows[1]
    assert len(second) == 1680
    assert not second[:SECOND_WINDOW_LEADING_ZEROS].any()
    assert second[SECOND_WINDOW_LEADING_ZEROS:].tolist() == audio[: 1680 - SECOND_WINDOW_LEADING_ZEROS].tolist()


def test_log_mel_matches_a_direct_transform_of_each_frame(
    model_dir: Path, load_script: Callable[[str], ModuleType]
) -> None:
    pytest.importorskip("scipy")
    inference = load_script("inference")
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

    centered = inference.Nemotron_3_5_AsrStreaming_0_6b_80ms.log_mel(audio, filters, window, frontend, center=True)
    later = inference.Nemotron_3_5_AsrStreaming_0_6b_80ms.log_mel(audio, filters, window, frontend, center=False)

    # Frame t is centered on sample 160 t in the first window and starts there in later windows.
    assert centered.shape == (1, 4000 // 160, 128) and later.shape == (1, (4000 - 512) // 160 + 1, 128)
    for index in (0, 1, 24):
        np.testing.assert_allclose(centered[0, index], frame(160 * index - 200), rtol=2e-3, atol=2e-3)
    for index in (0, 21):
        np.testing.assert_allclose(later[0, index], frame(160 * index + 56), rtol=2e-3, atol=2e-3)


def test_performance_times_the_first_recordings_with_the_shared_speech_measurement(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    speech_measurement_clock: Any,
    write_silent_fleurs: Callable[[Path, dict[str, int]], None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    benchmark = load_script("performance")
    write_silent_fleurs(tmp_path / "dataset", {"3.wav": 9, "1.wav": 16, "2.wav": 15})
    # An MPK and CPU assets in separate folders, presented to the model as one package.
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/runtime_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "build").mkdir()
    mpk = tmp_path / "build" / MPK
    mpk.write_bytes(b"encoder")
    heard, languages, packages = [], [], []
    stage_clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(speech_transcript, "time", SimpleNamespace(perf_counter=lambda: stage_clock.now))

    class FakeInference:
        config = {"chunk_ms": 80}
        run = SimpleNamespace(json=lambda: json.dumps({"schema": "sima.neat.graph_run"}))

        def __init__(self, model_package_dir: Path) -> None:
            packages.append(sorted(path.name for path in model_package_dir.iterdir()))
            assert (model_package_dir / "model").resolve() == (tmp_path / "assets").resolve()

        def __enter__(self) -> FakeInference:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def transcribe(
            self, audio: np.ndarray, *, language: str, on_stage_end: Callable[[str], None] | None = None
        ) -> Any:
            languages.append(language)
            heard.append(len(audio) // SAMPLE_RATE_HZ)
            # Half real time.
            speech_measurement_clock.now += len(audio) / SAMPLE_RATE_HZ / 2
            # A first step, then two steps of 500 ms that spend half their time in the encoder.
            if on_stage_end is not None:
                on_stage_end("features")
                on_stage_end("encoder")
            yield ""
            for _ in range(2):
                stage_clock.now += 0.125
                if on_stage_end is not None:
                    on_stage_end("features")
                stage_clock.now += 0.25
                if on_stage_end is not None:
                    on_stage_end("encoder")
                stage_clock.now += 0.125
                yield "Full transcript"

    monkeypatch.setattr(benchmark, "Nemotron_3_5_AsrStreaming_0_6b_80ms", FakeInference)
    arguments = [
        "--mpk",
        str(mpk),
        "--resources",
        str(tmp_path / "assets"),
        "--dataset",
        f"fleurs-en-us-test={tmp_path / 'dataset'}",
    ]

    benchmark.main([*arguments, "--output", str(tmp_path / "results")])

    assert packages == [["model", "nemotron_3_5_asr_streaming_0_6b_80ms_staged_mpk.tar.gz"]]

    # Every recording starts with the prompt the accuracy stage uses.
    assert set(languages) == {"en-US"} == {load_script("accuracy").PROMPT_LANGUAGE} and len(languages) == 8
    # 1.wav and 2.wav hold 31 s, so 3.wav is left out: two warm-up passes and two measured ones.
    assert heard == [16, 15] * 4
    report = json.loads((tmp_path / "results/model-report.json").read_text(encoding="utf-8"))
    schema = json.loads((Path(__file__).parents[4] / "schemas/model-report.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(report)
    metrics = report["metrics"]
    assert metrics["rtfx"] == 2 and metrics["latency_avg_ms"] == 500
    assert [metrics[f"{stage}_latency_ms"] for stage in ("feature", "encoder", "decoder")] == [125, 250, 125]
    assert "throughput_fps" not in metrics
    component = report["components"]["model"]
    assert component["execution_plan"]["status"] == "unavailable"
    assert component["mla_layer_stats"] == {"status": benchmark.MLA_STATS_UNAVAILABLE, "layers": []}
    assert component["mla_stage_stats"] == {"status": benchmark.MLA_STATS_UNAVAILABLE, "stages": []}
    assert "en-US language prompt" in report["workload"] and "80 ms cached chunks" in report["workload"]
    assert "Not timed: reading the WAV files" in report["workload"]
    encoder_run = json.loads((tmp_path / "results/encoder-run.json").read_text(encoding="utf-8"))
    assert encoder_run == {"schema": "sima.neat.graph_run"}
    assert json.loads(capsys.readouterr().out)["rtfx"] == 2


def test_stage_timing_includes_mel_padding_in_features_and_cache_update_in_encoder(
    model_dir: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    inference = load_script("inference")
    config = _runtime_config(model_dir, load_script)
    transcriber = _fake_transcriber(inference, config, monkeypatch)
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(speech_transcript, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    pad = np.pad

    def timed_pad(array: np.ndarray, widths: Any) -> np.ndarray:
        if array.ndim == 3:  # mel frames
            clock.now += 1
        if array.ndim == 4:  # subsampling cache
            clock.now += 2
        return pad(array, widths)

    def decode(tokens: list[int], *, skip_special_tokens: bool) -> str:
        clock.now += 3
        return "Hello"

    monkeypatch.setattr(inference.np, "pad", timed_pad)
    transcriber.tokenizer.decode = decode
    transcribe = speech_timing.timed_transcribe(functools.partial(transcriber.transcribe, language="en-US"))
    steps = list(transcribe(np.ones(900, np.float32)))
    assert steps == [speech_transcript.Step("Hello", {"features": 1, "encoder": 2, "decoder": 3}, 6)] * 2


@pytest.fixture
def counting_transcriber(
    model_dir: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> Any:
    """A transcriber whose text holds one "a" per window its recording has decoded."""
    inference = load_script("inference")
    transcriber = _fake_transcriber(inference, _runtime_config(model_dir, load_script), monkeypatch)

    def decoder(*_: Any) -> SimpleNamespace:
        tokens = []
        return SimpleNamespace(tokens=tokens, step=lambda encoded: tokens.append(1))

    monkeypatch.setattr(inference, "_Decoder", decoder)
    transcriber.tokenizer.decode = lambda tokens, **_: "a" * len(tokens)
    return transcriber


def test_manual_steps_match_transcribe_and_each_recording_starts_from_zero_states(counting_transcriber: Any) -> None:
    transcriber = counting_transcriber
    audio = np.ones(900, np.float32)
    first, second = transcriber.audio_windows(audio)

    state = transcriber.new_state(language="en-US")
    manual = [transcriber.infer(first, state), transcriber.infer(second, state)]
    streamed = [list(transcriber.transcribe(audio, language="en-US")) for _ in range(2)]

    assert streamed == [manual, manual] == [["a", "aa"]] * 2
    # Each recording's first call starts from the zero states, and each later call from the previous outputs.
    assert [call["sub1"] == "zero" for call in transcriber.calls] == [True, False] * 3


def test_each_recording_chooses_its_language_on_the_same_instance(counting_transcriber: Any) -> None:
    transcriber = counting_transcriber
    audio = np.ones(900, np.float32)
    first, _ = transcriber.audio_windows(audio)

    list(transcriber.transcribe(audio, language="auto"))
    list(transcriber.transcribe(audio))
    transcriber.infer(first, transcriber.new_state(language="auto"))

    assert [int(call["language_one_hot"].argmax()) for call in transcriber.calls] == [101, 101, 0, 0, 101]
    assert all(call["language_one_hot"].sum() == 1 for call in transcriber.calls)


MPK = "nemotron_3_5_asr_streaming_0_6b_80ms_w8a16_mpk.tar.gz"
ASSETS = (
    "runtime_config.json",
    "processor_config.json",
    "frontend.npz",
    "tokenizer.json",
    "predictor_cpu_int8.onnx",
    "joiner_cpu_int8.onnx",
)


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
    model = inference.Nemotron_3_5_AsrStreaming_0_6b_80ms
    assets = Mock(return_value=({"inputs": [{"name": "features"}]}, {"en-US": 0, "auto": 1}, None, None, None))
    monkeypatch.setattr(inference, "pyneat", Mock())
    monkeypatch.setattr(model, "_load_assets", assets)
    monkeypatch.setattr(model, "_load_cpu_decoder", lambda self, path: (None, None))
    monkeypatch.setattr(model, "_build_encoder_graph", lambda self, path: (path, Mock()))
    monkeypatch.setattr(model, "_shared_zero_states", lambda self: ({}, []))

    def transcribe(self: Any, samples: np.ndarray, **options: str) -> Iterator[str]:
        np.testing.assert_array_equal(samples, np.array([-1, 0, 0.5], np.float32))
        assert self.model == package / MPK
        yield "Hello"
        yield "Hello world"

    monkeypatch.setattr(model, "transcribe", transcribe)

    assert inference.main(["--model-package-dir", str(package), "--audio", str(audio)]) == 0

    assets.assert_called_once_with(package / "model")
    assert capsys.readouterr().out == "Hello world\n"
