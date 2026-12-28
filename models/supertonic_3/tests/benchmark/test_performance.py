from __future__ import annotations

import json
import math
import queue
import sys
import wave
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

VOICES = ("F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5")
MAX_LENGTH = 192
LATENT_CHANNELS = 144
TEXT_CHANNELS = 256
WAVEFORM_SAMPLES = MAX_LENGTH * 3_072


class _FakeTensor:
    """Test double matching pyneat.Tensor.from_numpy's writable C-order requirements."""

    def __init__(self, array: np.ndarray, layout: Any = None) -> None:
        self.array = array.copy()
        self.layout = layout

    def to_numpy(self, *, copy: bool = False) -> np.ndarray:
        return self.array.copy() if copy else self.array


class _FakeRunner:
    """In-memory ModelRunner stub supporting run(), push(), pull(), close_input(), and close()."""

    def __init__(
        self,
        component: str,
        handler: Callable[[list[_FakeTensor]], np.ndarray],
        *,
        run_options: Any = None,
    ) -> None:
        self.component = component
        self.handler = handler
        self.run_options = run_options
        self.calls: list[list[np.ndarray]] = []
        self.closed = False
        self.input_closed = False
        self._outputs: queue.Queue[Any] = queue.Queue()

    def run(self, tensors: list[_FakeTensor], *, timeout_ms: int = 10_000) -> SimpleNamespace:
        self.calls.append([tensor.to_numpy(copy=True) for tensor in tensors])
        output = self.handler(tensors)
        if output is None:
            return SimpleNamespace(tensors=[])
        return SimpleNamespace(tensors=[_FakeTensor(output)])

    def push(self, tensors: list[_FakeTensor]) -> bool:
        if self.input_closed:
            return False
        self.calls.append([tensor.to_numpy(copy=True) for tensor in tensors])
        output = self.handler(tensors)
        self._outputs.put(SimpleNamespace(tensors=[] if output is None else [_FakeTensor(output)]))
        return True

    def pull(self, timeout_ms: int = 10_000) -> SimpleNamespace:
        item = self._outputs.get(timeout=2.0)
        if item is None:
            return SimpleNamespace(tensors=[])
        return item

    def close_input(self) -> None:
        if not self.input_closed:
            self.input_closed = True
            self._outputs.put(None)

    def close(self) -> None:
        self.closed = True


class _FakeModel:
    def __init__(
        self,
        path: str,
        *,
        batch_size: int,
        handler: Callable[[list[_FakeTensor]], np.ndarray],
        built: list[_FakeRunner],
    ) -> None:
        self.path = path
        self._batch_size = batch_size
        self._handler = handler
        self._built = built
        self.build_calls = 0

    def compiled_batch_size(self) -> int:
        return self._batch_size

    def build(self, seeds: list[_FakeTensor], *, run_options: Any = None) -> _FakeRunner:
        self.build_calls += 1
        component = "vector_estimator" if "vector_estimator" in self.path else "vocoder"
        runner = _FakeRunner(component, self._handler, run_options=run_options)
        self._built.append(runner)
        return runner


def _make_package(root: Path, *, build: str = "w8a16_w16a16") -> Path:
    """Create a minimal valid extracted Supertonic 3 package directory."""
    root.mkdir(parents=True, exist_ok=True)
    (root / f"supertonic_3_{build}_vector_estimator_mpk.tar.gz").write_bytes(b"vector-mpk")
    (root / f"supertonic_3_{build}_vocoder_mpk.tar.gz").write_bytes(b"vocoder-mpk")

    rope_bank = np.zeros((MAX_LENGTH, 1, 64, 1, MAX_LENGTH), dtype=np.float32)
    for idx in range(MAX_LENGTH):
        rope_bank[idx].fill(float(idx + 1))

    np.savez(
        root / "supertonic_runtime_data.npz",
        rope_sin_cos_by_length=rope_bank,
        conditional_style_key=np.full((1, 50, TEXT_CHANNELS), 0.25, dtype=np.float32),
        unconditional_text=np.full((1, TEXT_CHANNELS, 1), -0.5, dtype=np.float32),
        unconditional_style_key=np.full((1, 50, TEXT_CHANNELS), -0.25, dtype=np.float32),
        unconditional_style_value=np.full((1, 50, TEXT_CHANNELS), 0.125, dtype=np.float32),
    )

    onnx_dir = root / "supertonic-3" / "onnx"
    voice_dir = root / "supertonic-3" / "voice_styles"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    voice_dir.mkdir(parents=True, exist_ok=True)

    # Index ASCII characters plus combining acute accent (U+0301) for NFKD tests; leave '#' (-1) unindexed.
    indexer = [-1] * 0x0400
    for code in range(32, 127):
        if chr(code) != "#":
            indexer[code] = code
    indexer[0x0301] = 200
    (onnx_dir / "unicode_indexer.json").write_text(json.dumps(indexer), encoding="utf-8")
    (onnx_dir / "duration_predictor.onnx").write_bytes(b"dp")
    (onnx_dir / "text_encoder.onnx").write_bytes(b"te")

    for index, voice_name in enumerate(VOICES, start=1):
        voice_doc = {
            "style_ttl": {"dims": [1, 50, TEXT_CHANNELS], "data": [float(index) * 0.1] * (50 * TEXT_CHANNELS)},
            "style_dp": {"dims": [1, 8, 16], "data": [float(index) * 0.05] * (8 * 16)},
        }
        (voice_dir / f"{voice_name}.json").write_text(json.dumps(voice_doc), encoding="utf-8")

    return root


def _install_fake_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    inference_module: ModuleType | None = None,
    vector_batch_size: int = 2,
    vocoder_batch_size: int = 1,
    duration_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    vector_handler: Callable[[list[_FakeTensor]], np.ndarray] | None = None,
    vocoder_handler: Callable[[list[_FakeTensor]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Install deterministic fake pyneat and onnxruntime modules and record calls."""
    recorded: dict[str, Any] = {
        "models": [],
        "runners": [],
        "from_numpy_arrays": [],
        "duration_calls": [],
        "text_calls": [],
        "telemetry_started": 0,
        "telemetry_stopped": 0,
    }

    def default_duration(text_ids: np.ndarray, style_dp: np.ndarray) -> float:
        # Distinct duration per sentence length and voice style, well inside the 192-frame limit.
        return 0.5 + 0.01 * int(text_ids.shape[1]) + float(style_dp.reshape(-1)[0])

    def default_vector(tensors: list[_FakeTensor]) -> np.ndarray:
        noisy_latent = tensors[0].to_numpy(copy=False)
        text_emb = tensors[1].to_numpy(copy=False)
        time_sin = tensors[6].to_numpy(copy=False)
        # Deterministic velocity depending on latent, text conditioning, and step embedding.
        text_signal = text_emb[..., :LATENT_CHANNELS] * 0.05
        step_bias = np.mean(time_sin, axis=-1, keepdims=True)
        return np.ascontiguousarray(noisy_latent * 0.1 + text_signal + step_bias * 0.02, dtype=np.float32)

    def default_vocoder(tensors: list[_FakeTensor]) -> np.ndarray:
        latent = tensors[0].to_numpy(copy=False)
        # Produce a deterministic waveform whose samples reflect the denoised latent.
        scale = float(np.tanh(np.mean(latent)))
        base = np.linspace(-0.5, 0.5, WAVEFORM_SAMPLES, dtype=np.float32)
        return np.ascontiguousarray((base * (0.25 + 0.5 * scale)).reshape(1, 1, 1152, 512), dtype=np.float32)

    v_handler = vector_handler or default_vector
    voc_handler = vocoder_handler or default_vocoder
    dur_fn = duration_fn or default_duration

    def fake_from_numpy(array: np.ndarray, *, copy: bool = False, layout: Any = None) -> _FakeTensor:
        assert array.flags.c_contiguous, "pyneat.Tensor.from_numpy requires C-contiguous input"
        assert array.flags.writeable, "pyneat.Tensor.from_numpy must not receive a read-only array"
        recorded["from_numpy_arrays"].append((array.shape, array.dtype))
        return _FakeTensor(array, layout=layout)

    def fake_model_ctor(path: str) -> _FakeModel:
        is_vector = "vector_estimator" in path
        model = _FakeModel(
            path,
            batch_size=vector_batch_size if is_vector else vocoder_batch_size,
            handler=v_handler if is_vector else voc_handler,
            built=recorded["runners"],
        )
        recorded["models"].append(model)
        return model

    class _FakeTelemetryMonitor:
        def __init__(self) -> None:
            self._running = False

        def start(self) -> None:
            self._running = True
            recorded["telemetry_started"] += 1

        def stop(self) -> SimpleNamespace:
            self._running = False
            recorded["telemetry_stopped"] += 1
            return SimpleNamespace(kind="telemetry")

        def running(self) -> bool:
            return self._running

    fake_pyneat = SimpleNamespace(
        Model=fake_model_ctor,
        Tensor=SimpleNamespace(from_numpy=fake_from_numpy),
        TensorLayout=SimpleNamespace(HWC="HWC"),
        RunOptions=lambda: SimpleNamespace(),
        OutputMemory=SimpleNamespace(Owned="Owned"),
        BenchmarkOptions=lambda: SimpleNamespace(),
        BenchmarkReport=lambda: SimpleNamespace(),
        TelemetryMonitor=_FakeTelemetryMonitor,
        Telemetry=SimpleNamespace,
    )

    class _FakeSession:
        def __init__(self, path: str, sess_options: Any = None, providers: Any = None) -> None:
            self.path = path

        def run(self, _outputs: Any, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            if self.path.endswith("duration_predictor.onnx"):
                recorded["duration_calls"].append({k: v.copy() for k, v in inputs.items()})
                dur = dur_fn(inputs["text_ids"], inputs["style_dp"])
                return [np.asarray([dur], dtype=np.float32)]

            recorded["text_calls"].append({k: v.copy() for k, v in inputs.items()})
            chars = int(inputs["text_ids"].shape[1])
            style_scale = float(inputs["style_ttl"].reshape(-1)[0])
            emb = np.broadcast_to(
                (inputs["text_ids"].astype(np.float32)[:, None, :] * 0.001 + style_scale),
                (1, TEXT_CHANNELS, chars),
            ).copy()
            return [emb]

    fake_ort = SimpleNamespace(
        SessionOptions=lambda: SimpleNamespace(),
        InferenceSession=_FakeSession,
    )

    monkeypatch.setitem(sys.modules, "pyneat", fake_pyneat)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    if inference_module is not None:
        monkeypatch.setattr(inference_module, "pyneat", fake_pyneat)
        monkeypatch.setattr(inference_module, "ort", fake_ort)
    return recorded


def test_text_normalization_splitting_and_indexing_rules(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_runtime(monkeypatch)
    inference = load_script("inference")
    cls = inference.Supertonic3

    assert cls.normalize_text("  \u201cHi\u201d \u2014 there  ") == '"Hi" - there.'
    assert cls.normalize_text("Done!") == "Done!"
    assert cls.normalize_text("Wow \U0001f600") == "Wow."
    assert cls.tag_sentence("Hi.", "en") == "<en>Hi.</en>"
    assert cls.character_budget("en") == 192 - 9

    long_text = " ".join(["word"] * 80) + ". Short one."
    sentences = cls.split_sentences(long_text, "en")
    assert len(sentences) >= 3 and sentences[-1] == "Short one."
    assert all(len(cls.tag_sentence(sentence, "en")) <= 192 for sentence in sentences)

    package = _make_package(tmp_path / "pkg")
    with cls(package) as tts:
        assert cls.encode_text_ids(cls.tag_sentence(cls.normalize_text("Café"), "en"), tts._indexer).min() >= 0


def test_time_table_and_rope_packing_match_runtime_inputs(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_runtime(monkeypatch)
    inference = load_script("inference")
    runtime_inputs = load_script("runtime_inputs")
    cls = inference.Supertonic3

    expected_time = runtime_inputs.build_time_table(cls.DENOISING_STEPS)
    for step in range(cls.DENOISING_STEPS):
        np.testing.assert_array_equal(cls.time_sinusoidal(step).reshape(-1), expected_time[step].reshape(-1))

    package = _make_package(tmp_path / "pkg")
    with cls(package) as tts:
        voice = tts.load_voice()
        prepared = tts.prepare_sentence("Hello from SiMa.", voice, "en")

        nchw_latent = prepared.latent_mask.reshape(1, 1, 1, MAX_LENGTH)
        nchw_text = prepared.branches[0]["text_mask"].reshape(1, MAX_LENGTH, 1, 1)
        expected_rope = runtime_inputs.pack_rope_input(
            tts._runtime_data["rope_sin_cos_by_length"], nchw_latent, nchw_text
        )
        np.testing.assert_array_equal(
            prepared.branches[0]["rope_tables"],
            expected_rope.transpose(0, 2, 3, 1).reshape(1, MAX_LENGTH, 128),
        )


def test_alternate_voices_change_conditioning(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_runtime(monkeypatch)
    inference = load_script("inference")
    package = _make_package(tmp_path / "pkg")

    with inference.Supertonic3(package) as tts:
        default_voice = tts.load_voice()
        alt_voice = tts.load_voice("M3")

        assert (default_voice.name, alt_voice.name) == ("F1", "M3")

        audio_f1 = tts.infer("Hello from SiMa.", default_voice, "en")
        audio_m3 = tts.infer("Hello from SiMa.", alt_voice, "en")
        assert audio_f1.size != audio_m3.size


def test_infer_runs_eight_dependent_steps_matches_batch_1_and_2_and_is_reproducible(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    package = _make_package(tmp_path / "pkg")

    recorded_b2 = _install_fake_runtime(monkeypatch, vector_batch_size=2)
    inference = load_script("inference")
    with inference.Supertonic3(package, seed=0) as tts_b2:
        voice = tts_b2.load_voice("F1")
        prepared = tts_b2.prepare_sentence("Hello from SiMa.", voice, "en")
        assert prepared.frames == math.ceil(prepared.duration_s * 44_100 / 3_072)
        assert prepared.latent_mask.sum() == prepared.frames
        assert prepared.branches[0]["text_mask"].sum() == prepared.characters
        assert np.all(prepared.branches[0]["text_emb"][:, prepared.characters :] == 0)

        audio_b2 = tts_b2.infer("Hello from SiMa.", voice, "en")
        assert audio_b2.dtype == np.float32 and audio_b2.ndim == 1
        assert audio_b2.size == int(prepared.duration_s * 44_100)

        vector_runner, vocoder_runner = recorded_b2["runners"]
        assert len(vector_runner.calls) == 8
        assert len(vocoder_runner.calls) == 1
        # Step 1 receives the updated latent from step 0, masked to zero past prepared.frames.
        step0_latent = vector_runner.calls[0][0][0]
        step1_latent = vector_runner.calls[1][0][0]
        assert not np.array_equal(step0_latent[:, : prepared.frames], step1_latent[:, : prepared.frames])
        assert np.all(step1_latent[:, prepared.frames :] == 0)
        # Step 0 and step 1 carry distinct sinusoidal timestep embeddings.
        assert not np.array_equal(vector_runner.calls[0][6], vector_runner.calls[1][6])

    # Same seed repeats byte for byte; seed 1 differs.
    _install_fake_runtime(monkeypatch, inference_module=inference, vector_batch_size=2)
    with inference.Supertonic3(package, seed=0) as tts_repeat:
        audio_repeat = tts_repeat.infer("Hello from SiMa.", tts_repeat.load_voice("F1"), "en")
    np.testing.assert_array_equal(audio_b2, audio_repeat)

    _install_fake_runtime(monkeypatch, inference_module=inference, vector_batch_size=2)
    with inference.Supertonic3(package, seed=1) as tts_seed1:
        audio_seed1 = tts_seed1.infer("Hello from SiMa.", tts_seed1.load_voice("F1"), "en")
    assert not np.array_equal(audio_b2, audio_seed1)

    # Batch-1 runs 16 vector calls (conditional then unconditional per step) and produces identical audio.
    recorded_b1 = _install_fake_runtime(monkeypatch, inference_module=inference, vector_batch_size=1)
    with inference.Supertonic3(package, seed=0) as tts_b1:
        audio_b1 = tts_b1.infer("Hello from SiMa.", tts_b1.load_voice("F1"), "en")
        assert len(recorded_b1["runners"][0].calls) == 16
        assert len(recorded_b1["runners"][1].calls) == 1
    np.testing.assert_allclose(audio_b1, audio_b2, rtol=1e-6, atol=1e-6)


def test_synthesize_yields_one_segment_per_sentence_in_order(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    package = _make_package(tmp_path / "pkg")
    _install_fake_runtime(monkeypatch, vector_batch_size=2)
    inference = load_script("inference")

    with inference.Supertonic3(package, seed=0) as tts:
        segments = list(tts.synthesize("First sentence. Second much longer sentence!", tts.load_voice("F1"), "en"))

    assert len(segments) == 2
    assert segments[0].size < segments[1].size


def test_cli_writes_44100_mono_wav(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    package = _make_package(tmp_path / "pkg")
    _install_fake_runtime(monkeypatch, vector_batch_size=2)
    inference = load_script("inference")

    out_wav = tmp_path / "speech.wav"
    rc = inference.main(
        ["--model-package-dir", str(package), "--text", "Hello from SiMa. Second line.", "--output", str(out_wav)]
    )
    assert rc == 0
    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as stream:
        assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (1, 2, 44_100)
        assert stream.getnframes() > 0
    assert "wrote" in capsys.readouterr().out


def test_performance_prechecks_reuses_handles_and_runs_real_conditioning(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _install_fake_runtime(monkeypatch, vector_batch_size=2)
    performance = load_script("performance")

    waveforms = []
    trim = performance.Supertonic3.trim_waveform

    def capture_audio(waveform, duration_s):
        audio = trim(waveform, duration_s)
        assert audio.size == int(duration_s * 44_100)
        waveforms.append(audio)
        return audio

    monkeypatch.setattr(performance.Supertonic3, "trim_waveform", staticmethod(capture_audio))

    # Simulate CI layout: MPKs in component subdirectories, runtime data in profile dir, resources separate.
    profile_dir = tmp_path / "compiled" / "supertonic_3" / "w8a16_w16a16"
    source_pkg = _make_package(tmp_path / "source_pkg")
    (profile_dir / "vector_estimator").mkdir(parents=True)
    (profile_dir / "vocoder").mkdir(parents=True)
    vector_mpk = profile_dir / "vector_estimator" / "supertonic_3_w8a16_w16a16_vector_estimator_mpk.tar.gz"
    vocoder_mpk = profile_dir / "vocoder" / "supertonic_3_w8a16_w16a16_vocoder_mpk.tar.gz"
    vector_mpk.write_bytes(b"vec")
    vocoder_mpk.write_bytes(b"voc")
    (profile_dir / "supertonic_runtime_data.npz").write_bytes((source_pkg / "supertonic_runtime_data.npz").read_bytes())

    resources = tmp_path / "resources"
    resources.mkdir()
    (resources / "supertonic-3").symlink_to(source_pkg / "supertonic-3")

    monkeypatch.setattr(performance, "WARMUP_SENTENCES", 1)
    monkeypatch.setattr(performance, "MEASURED_SENTENCES", 2)
    monkeypatch.setattr(performance, "MIN_DURATION_S", 0)
    monkeypatch.setattr(performance, "IN_FLIGHT", 2)

    measured_components: list[tuple[str, Any]] = []

    def fake_measure_component(name: str, model: Any) -> Any:
        # Both precheck and pipeline runners must be closed before per-component measurement.
        assert all(runner.closed for runner in recorded["runners"])
        measured_components.append((name, model))
        return SimpleNamespace(name=name)

    saved_calls: list[dict[str, Any]] = []

    def fake_from_performance(benchmark_report: Any, models: Any, *, workload: str, telemetry: Any, components: Any):
        saved_calls.append(
            {
                "benchmark": benchmark_report,
                "models": models,
                "workload": workload,
                "telemetry": telemetry,
                "components": components,
            }
        )
        return SimpleNamespace(save=lambda out: Path(out).mkdir(parents=True, exist_ok=True))

    monkeypatch.setattr(performance, "measure_component", fake_measure_component)
    monkeypatch.setattr(performance.model_report, "from_performance", fake_from_performance)

    out_dir = tmp_path / "out"
    performance.main(
        [
            "--mpk",
            f"vector_estimator={vector_mpk}",
            "--mpk",
            f"vocoder={vocoder_mpk}",
            "--resources",
            str(resources),
            "--output",
            str(out_dir),
        ]
    )

    assert len(recorded["models"]) == 2
    # Precheck built 2 runners (closed), then Pipeline built 2 runners (closed).
    assert len(recorded["runners"]) == 4
    assert all(runner.closed for runner in recorded["runners"])
    assert [name for name, _ in measured_components] == ["vector_estimator", "vocoder"]
    assert measured_components[0][1] is recorded["models"][0]
    assert measured_components[1][1] is recorded["models"][1]

    # Every vocoder output, including the queued pass, becomes audio with fresh noise.
    assert len(waveforms) == sum(len(runner.calls) for runner in recorded["runners"] if runner.component == "vocoder")
    assert not np.array_equal(waveforms[-2], waveforms[-1])

    # Real CPU front-end ran for precheck + seed + latency + throughput.
    assert len(recorded["duration_calls"]) >= 5
    assert len(recorded["text_calls"]) >= 5
    # Verify real predicted-duration latent mask was sent (not all-ones synthetic mask).
    pipeline_vector_runner = recorded["runners"][2]
    latent_mask_sent = pipeline_vector_runner.calls[0][4]
    assert 0 < latent_mask_sent[0].sum() < MAX_LENGTH

    assert len(saved_calls) == 1
    assert "Not timed:" in saved_calls[0]["workload"]
    assert saved_calls[0]["benchmark"].throughput_samples >= 2
    assert recorded["telemetry_started"] == 1 and recorded["telemetry_stopped"] == 1


def test_failed_performance_precheck_stops_before_timing(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = _install_fake_runtime(monkeypatch, vocoder_handler=lambda _tensors: None)
    performance = load_script("performance")
    pkg = _make_package(tmp_path / "pkg")
    benchmark_spy = MagicMock()
    monkeypatch.setattr(performance, "benchmark", benchmark_spy)

    with pytest.raises(RuntimeError, match="vocoder returned nothing"):
        performance.main(
            [
                "--mpk",
                f"vector_estimator={pkg / 'supertonic_3_w8a16_w16a16_vector_estimator_mpk.tar.gz'}",
                "--mpk",
                f"vocoder={pkg / 'supertonic_3_w8a16_w16a16_vocoder_mpk.tar.gz'}",
                "--resources",
                str(pkg),
                "--output",
                str(tmp_path / "out"),
            ]
        )

    assert all(runner.closed for runner in recorded["runners"])
    benchmark_spy.assert_not_called()


def test_throughput_stage_failure_stops_stages_and_closes_runners(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def failing_vector(tensors: list[_FakeTensor]) -> np.ndarray:
        nonlocal calls
        calls += 1
        # Let warmup + latency finish, then fail inside the overlapped throughput pass.
        if calls > 16:
            raise RuntimeError("vector estimator failed")
        return np.zeros((2, 1, 192, LATENT_CHANNELS), dtype=np.float32)

    recorded = _install_fake_runtime(monkeypatch, vector_batch_size=2, vector_handler=failing_vector)
    performance = load_script("performance")
    pkg = _make_package(tmp_path / "pkg")
    monkeypatch.setattr(performance, "WARMUP_SENTENCES", 1)
    monkeypatch.setattr(performance, "MEASURED_SENTENCES", 1)
    monkeypatch.setattr(performance, "MIN_DURATION_S", 0)
    monkeypatch.setattr(performance, "IN_FLIGHT", 2)

    with performance.Supertonic3(pkg) as tts:
        voice = tts.load_voice("F1")
    with pytest.raises(RuntimeError, match="vector estimator failed"):
        performance.benchmark(tts, voice)

    assert all(runner.closed for runner in recorded["runners"])
    assert recorded["telemetry_started"] == recorded["telemetry_stopped"]


def test_throughput_vocoder_stall_raises_and_closes_runners(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    vocoder_calls = 0

    def stalling_vocoder(_tensors: list[_FakeTensor]) -> np.ndarray | None:
        nonlocal vocoder_calls
        vocoder_calls += 1
        # Succeed for warmup + latency (2 calls) + 1 throughput warmup call, then stall.
        if vocoder_calls > 3:
            return None
        return np.zeros((1, 1, 1152, 512), dtype=np.float32)

    recorded = _install_fake_runtime(monkeypatch, vector_batch_size=2, vocoder_handler=stalling_vocoder)
    performance = load_script("performance")
    pkg = _make_package(tmp_path / "pkg")
    monkeypatch.setattr(performance, "WARMUP_SENTENCES", 1)
    monkeypatch.setattr(performance, "MEASURED_SENTENCES", 1)
    monkeypatch.setattr(performance, "MIN_DURATION_S", 0)
    monkeypatch.setattr(performance, "IN_FLIGHT", 2)

    with performance.Supertonic3(pkg) as tts:
        voice = tts.load_voice("F1")
    with pytest.raises(RuntimeError, match="stopped before the measured span ended|stalled"):
        performance.benchmark(tts, voice)

    assert all(runner.closed for runner in recorded["runners"])
    assert recorded["telemetry_started"] == 1 and recorded["telemetry_stopped"] == 1


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_each_components_execution_plan(performance: dict[str, Any]) -> None:
    assert set(performance["components"]) == {"vector_estimator", "vocoder"}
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
