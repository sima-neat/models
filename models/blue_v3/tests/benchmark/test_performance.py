from __future__ import annotations

import hashlib
import json
import sys
import wave
from collections import deque
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

LATENT_SHAPE = (1, 192, 144)
FRAME = 3072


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


def test_performance_reports_valid_audio_per_second(performance: dict[str, Any]) -> None:
    metrics = performance["metrics"]
    assert metrics["tts_rtfx"] > 0
    assert metrics["latency_p95_ms"] >= metrics["latency_p50_ms"] > 0
    assert 0 < metrics["tts_rtfx"] / metrics["throughput_fps"] <= 192 * FRAME / 44100
    assert "FLEURS English" in performance["workload"]


class _Tensor:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value.copy()

    def to_numpy(self, *, copy: bool) -> np.ndarray:
        return self.value.copy()


class _Runner:
    def __init__(self, predict) -> None:
        self.predict = predict
        self.queued = deque()
        self.closed = False

    def run(self, tensors, timeout_ms):
        # Like Neat's runner, this returns the oldest result, which another caller may have queued.
        self.push(tensors)
        return self.queued.popleft()

    def push(self, tensors) -> bool:
        assert not self.closed
        self.queued.append([_Tensor(self.predict(*(tensor.value for tensor in tensors)))])
        return True

    def pull(self, timeout_ms):
        return SimpleNamespace(tensors=self.queued.popleft())

    def close(self) -> None:
        self.closed = True


def _estimator(latent, text, style, key, latent_mask, text_mask, time, rope):
    # Slot, text, step and the padding mask all change the prediction.
    shift = np.arange(2, dtype=np.float32)[:, None, None, None] + text[..., :144] + time.mean(axis=-1, keepdims=True)
    return latent * 0.1 + shift * 0.01 + (1 - latent_mask)


def _vocoder(latent):
    frames = np.tanh(latent[0].mean(axis=1))
    return np.repeat(frames, FRAME).astype(np.float32).reshape(1, 1152, 512)


@pytest.fixture
def tts(load_script, monkeypatch, tmp_path):
    """The inference class on a small package, with PyNeat and the two text graphs replaced."""
    package = tmp_path / "package"
    runtime = package / "blue_v3"
    runtime.mkdir(parents=True)
    for component in ("vector_estimator", "vocoder"):
        (package / f"blue_v3_w8a16_w16a16_{component}_mpk.tar.gz").touch()
    voice = {
        "speed_scale": {"en": 2.0},
        "style_dp": {"dims": [1, 8, 16], "data": [1.0] * 128},
        "style_ttl": {"dims": [1, 50, 256], "data": [2.0] * 12800},
    }
    (runtime / "noa.json").write_text(json.dumps(voice))
    rng = np.random.default_rng(0)
    np.savez(
        runtime / "blue_v3_runtime_data.npz",
        rope_sin_cos_by_length=rng.random((192, 1, 64, 1, 192), np.float32),
        unconditional_text=np.full((1, 256, 1), -1, np.float32),
        unconditional_style_value=np.zeros((1, 50, 256), np.float32),
        conditional_style_key=np.ones((1, 50, 256), np.float32),
        unconditional_style_key=np.zeros((1, 50, 256), np.float32),
        time_frequencies=np.linspace(1, 0.1, 32, dtype=np.float32),
    )

    class Session:
        def __init__(self, path: Path) -> None:
            self.duration = path.name.startswith("duration")

        def run(self, _, feeds):
            ids = feeds["text_ids"]
            assert feeds["text_mask"].shape == (1, 1, ids.size)
            # Half a latent frame per token after the speed scale, so odd lengths round up.
            seconds = np.array([ids.size * FRAME / 44100], np.float32)
            return [seconds] if self.duration else [np.broadcast_to(ids[:, None], (1, 256, ids.size)) * np.float32(0.1)]

    inference = load_script("inference")
    created, runners = [], []

    def model(path):
        predict, batch = (_vocoder, 1) if path.endswith("vocoder_mpk.tar.gz") else (_estimator, 2)

        def build(tensors, run_options):
            runners.append(_Runner(predict))
            return runners[-1]

        return SimpleNamespace(compiled_batch_size=lambda: batch, build=build)

    def from_numpy(value, *, copy, layout):
        assert copy and value.flags.c_contiguous and value.flags.writeable
        created.append(value.shape)
        return _Tensor(value)

    pyneat = SimpleNamespace(
        Model=model,
        Tensor=SimpleNamespace(from_numpy=from_numpy),
        TensorLayout=SimpleNamespace(HWC="HWC"),
        RunOptions=SimpleNamespace,
        OverflowPolicy=SimpleNamespace(Block="block"),
        OutputMemory=SimpleNamespace(Owned="owned"),
    )
    monkeypatch.setattr(inference, "pyneat", pyneat)
    monkeypatch.setattr(inference, "cpu_session", Session)
    with inference.BlueV3(package) as model_under_test:
        model_under_test.created, model_under_test.runners = created, runners
        model_under_test.package, model_under_test.module = package, inference
        yield model_under_test


def test_predicted_duration_and_text_length_control_the_estimator_inputs(tts, load_script) -> None:
    runtime = load_script("runtime_inputs")
    prepared = tts.prepare_sentence([8, 1, 5], seed=11)
    inputs = [tensor.value for tensor in tts.vector_inputs(prepared, prepared.noise, 3)]
    latent, text, style, key, latent_mask, text_mask, time, rope = inputs

    # The shapes the estimator was converted with, channels last and with both guidance slots.
    contract = load_script("vector_contract").COMPILED_INPUT_SHAPES.values()
    assert [value.shape for value in inputs] == [(2, h, w, c) for _, c, h, w in contract]
    assert prepared.frames == 2
    np.testing.assert_allclose(text[0, 0, :4, 0], [0.8, 0.1, 0.5, 0], rtol=1e-6)
    assert (text[1] == -1).all()
    assert [style[slot].max() for slot in (0, 1)] == [2, 0] and [key[slot].max() for slot in (0, 1)] == [1, 0]
    assert latent_mask[0].sum() == 2 and text_mask[0].sum() == 3
    noise = np.random.RandomState(11).randn(1, 144, 2).astype(np.float32)
    np.testing.assert_array_equal(latent[0, 0, :2].T, noise[0])
    np.testing.assert_array_equal(latent[0], latent[1])
    assert not latent[:, :, 2:].any()

    # The application's step and rotary tables equal the ones the compile verified.
    with np.load(tts.runtime_dir / "blue_v3_runtime_data.npz") as data:
        times = runtime.build_time_table(8, data["time_frequencies"])
        packed = runtime.pack_rope_input(data[runtime.ROPE_TABLE_KEY], latent_mask[0], text_mask[0])
    np.testing.assert_array_equal(time[0].ravel(), times[3].ravel())
    np.testing.assert_array_equal(rope[1], packed.transpose(0, 2, 3, 1)[0])

    with pytest.raises(ValueError, match="token IDs"):
        tts.prepare_sentence([1] * 193)
    tts._speed = 0.01
    with pytest.raises(ValueError, match="predicted"):
        tts.prepare_sentence([1, 2])


def test_a_step_creates_only_the_latent_tensor(tts) -> None:
    prepared = tts.prepare_sentence([1, 2, 3])
    tts.created.clear()

    tts.infer(prepared)

    assert tts.created == [(2, *LATENT_SHAPE)] * 8 + [LATENT_SHAPE]


def test_guidance_updates_only_valid_frames(tts) -> None:
    prepared = SimpleNamespace(frames=1)
    velocity = np.stack((np.full(LATENT_SHAPE, 2, np.float32), np.ones(LATENT_SHAPE, np.float32)))
    latent = np.zeros(LATENT_SHAPE, np.float32)
    for _ in range(8):
        latent = tts.guided_update(prepared, latent, velocity)

    assert (latent[0, 0] == 5).all() and not latent[0, 1:].any()


def test_overlapped_sentences_match_synchronous_inference_in_order(tts, load_script, monkeypatch) -> None:
    performance = load_script("performance")
    prompts = [[1], [3] * 7, [2] * 4, [4] * 9, [6] * 2]
    expected = [performance.synthesize(tts, ids) for ids in prompts]
    finished = []
    limit_peak = tts.limit_peak

    def record(waveform):
        finished.append(limit_peak(waveform))
        return finished[-1]

    monkeypatch.setattr(tts, "limit_peak", record)
    with closing(performance.overlapped_audio(tts, prompts)) as audio:
        counts = [next(audio) for _ in range(10)]

    assert counts == [waveform.size for waveform in expected] * 2
    for actual, waveform in zip(finished, expected * 2, strict=False):
        np.testing.assert_array_equal(actual, waveform)


def test_a_failed_step_closes_the_runners_and_the_next_sentence_runs(tts, monkeypatch) -> None:
    prepared = tts.prepare_sentence([1, 2])
    expected = tts.infer(prepared)
    first = list(tts.runners)
    monkeypatch.setattr(first[0], "predict", lambda *_: np.full((2, *LATENT_SHAPE), np.nan, np.float32))

    with pytest.raises(RuntimeError, match="vector_estimator returned non-finite"):
        tts.infer(prepared)

    assert all(runner.closed for runner in first)
    np.testing.assert_array_equal(tts.infer(prepared), expected)


def test_cli_joins_chunks_with_a_gap_and_one_gain(tts, monkeypatch, tmp_path, capsys) -> None:
    waveforms = {(1,): np.full(4, 2, np.float32), (2,): np.full(4, 1, np.float32)}
    seeds = []
    cls = tts.module.BlueV3

    def prepare(self, ids, seed):
        seeds.append(seed)
        return tuple(ids)

    monkeypatch.setattr(cls, "english_chunks", lambda self, text: [[1], [2]])
    monkeypatch.setattr(cls, "prepare_sentence", prepare)
    monkeypatch.setattr(cls, "infer", lambda self, prepared: waveforms[prepared])
    output = tmp_path / "speech.wav"

    tts.module.main(["--model-package-dir", str(tts.package), "--text", "Hello. Bye.", "--output", str(output)])

    with wave.open(str(output)) as stream:
        assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (44100, 1, 2)
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
    assert seeds == [11, 12]
    assert pcm.size == 4 + 4410 + 4
    assert not pcm[4:-4].any()
    # The louder chunk reaches 0.95 and the other keeps its ratio to it.
    assert set(pcm[:4]) == {int(0.95 * 32767)} and set(pcm[-4:]) == {int(0.475 * 32767)}
    assert "0.10 s" in capsys.readouterr().out


def test_throughput_counts_only_complete_audio_in_the_measured_cycles(load_script, monkeypatch) -> None:
    monitor = Mock()
    monitor.running.return_value = False
    monkeypatch.setitem(sys.modules, "pyneat", SimpleNamespace(TelemetryMonitor=lambda: monitor, Telemetry=object))
    performance = load_script("performance")
    samples = (size for size in [100, 100, 1, 2, 3, 4, 100])
    monkeypatch.setattr(performance, "overlapped_audio", lambda *_: samples)
    monkeypatch.setattr(performance, "time", SimpleNamespace(perf_counter=iter([10, 11, 12]).__next__))
    monkeypatch.setattr(performance, "MIN_DURATION_S", 1)
    monkeypatch.setattr(performance, "MEASURED_SENTENCES", 3)

    result = performance.measure_throughput(SimpleNamespace(SAMPLE_RATE_HZ=10, close=Mock()), [[1], [2]])

    assert (result.sentences, result.audio_seconds, result.seconds) == (4, 1.0, 2)
    assert result.telemetry is monitor.stop.return_value
    monitor.start.assert_called_once()
    monitor.stop.assert_called_once()


def test_component_inputs_ignore_steps_the_throughput_pass_left_queued(tts, load_script, monkeypatch) -> None:
    performance = load_script("performance")
    monkeypatch.setattr(performance.pyneat, "TelemetryMonitor", Mock, raising=False)
    monkeypatch.setattr(performance, "MIN_DURATION_S", 0)
    monkeypatch.setattr(performance, "MEASURED_SENTENCES", 1)
    prompts = [[2, 5, 3], [4, 1], [7, 7, 7, 7]]
    expected = performance.component_inputs(tts, prompts[1])["vocoder"][0].value

    performance.measure_throughput(tts, prompts)

    np.testing.assert_array_equal(performance.component_inputs(tts, prompts[1])["vocoder"][0].value, expected)


def test_each_component_is_measured_on_one_sentences_real_inputs(tts, load_script, monkeypatch) -> None:
    performance = load_script("performance")
    ids = [2, 5, 3]
    decoded = []
    decode = tts.decode
    monkeypatch.setattr(tts, "decode", lambda prepared, latent: decoded.append(latent) or decode(prepared, latent))
    tts.infer(tts.prepare_sentence(ids))

    inputs = performance.component_inputs(tts, ids)

    contract = load_script("vector_contract").COMPILED_INPUT_SHAPES.values()
    assert [tensor.value.shape for tensor in inputs["vector_estimator"]] == [(2, h, w, c) for _, c, h, w in contract]
    np.testing.assert_array_equal(inputs["vector_estimator"][0].value[0], tts.prepare_sentence(ids).noise)
    np.testing.assert_array_equal(inputs["vocoder"][0].value, decoded[0])

    monkeypatch.setattr(performance.pyneat, "BenchmarkOptions", SimpleNamespace, raising=False)
    monkeypatch.setattr(performance.model_report, "from_performance", lambda benchmark, models, workload: workload)
    model = Mock()
    model.benchmark.return_value = SimpleNamespace(fps=1.0, latency_ms=1.0)
    performance.measure_component("vocoder", model, inputs["vocoder"])
    assert model.benchmark.call_args.args[0].inputs is inputs["vocoder"]


def test_performance_pins_unique_single_chunk_prompts_by_length(load_script, tmp_path, monkeypatch) -> None:
    performance = load_script("performance")
    texts = [*range(13, 0, -1), 2, 14]  # A second recording of prompt 2 and a two-chunk prompt.
    rows = [f"{text}\t{i}.wav\t{text}\tignored\tx\t1000\tMALE" for i, text in enumerate(texts)]
    (tmp_path / "test.tsv").write_text("\n".join(rows), encoding="utf-8")

    token = 7

    def chunks(text):
        return [[1], [2]] if text == "14" else [[token] * int(text)]

    tts = SimpleNamespace(english_chunks=chunks)
    expected = [[7] * length for length in [*range(1, 12), 13]]
    digest = hashlib.sha256(json.dumps(expected, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(performance, "PROMPT_SHA256", digest)
    assert performance.select_prompts(tts, tmp_path) == expected

    token = 8
    with pytest.raises(ValueError, match="FLEURS phoneme IDs changed"):
        performance.select_prompts(tts, tmp_path)
