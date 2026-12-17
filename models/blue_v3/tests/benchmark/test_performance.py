from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_each_components_execution_plan(performance: dict[str, Any]) -> None:
    assert list(performance["components"]) == ["vector_estimator", "vocoder"]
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


def test_performance_reports_valid_audio_per_second(performance):
    metrics = performance["metrics"]
    assert metrics["tts_rtfx"] > 0
    assert metrics["latency_p95_ms"] >= metrics["latency_p50_ms"] > 0
    assert 0 < metrics["tts_rtfx"] / metrics["throughput_fps"] <= 192 * 3072 / 44100
    assert "FLEURS English" in performance["workload"]


def _runtime_assets(directory):
    for name in (
        "duration_predictor_style.onnx", "text_encoder.onnx", "noa.json", "blue_v3_runtime_data.npz",
        "vocab.json", "polyg2p_data/en.lex", "polyg2p_data/en.g2p", "polyg2p_data/en-large.g2p",
    ):
        path = directory / "blue_v3" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


@pytest.mark.parametrize("script", ["performance", "accuracy"])
def test_runtime_assets_follow_the_package_or_staged_component(load_script, tmp_path, script):
    runtime_path = load_script(script).runtime_path
    package = tmp_path / "package"
    _runtime_assets(package)
    _runtime_assets(tmp_path)
    staged = {"vector_estimator": tmp_path / "vector_estimator" / "model.tar.gz"}
    installed = {"vector_estimator": package / "model.tar.gz"}

    assert runtime_path(staged, package) == package / "blue_v3"
    assert runtime_path(staged, tmp_path / "licenses") == tmp_path / "blue_v3"
    assert runtime_path(installed, None) == package / "blue_v3"


@pytest.mark.parametrize("missing", [None, "blue_v3_runtime_data.npz", "polyg2p_data/en.g2p", "noa.json"])
def test_incomplete_runtime_names_the_missing_file_and_recovery(load_script, tmp_path, missing):
    performance = load_script("performance")
    if missing:
        _runtime_assets(tmp_path)
        (tmp_path / "blue_v3" / missing).unlink()

    with pytest.raises(SystemExit, match="extract.*ZIP") as exc:
        performance.runtime_path({"vector_estimator": tmp_path / "model.tar.gz"}, tmp_path / "licenses")
    assert (missing or "blue_v3") in str(exc.value)


@pytest.mark.parametrize("missing", ["scorer.onnx", "scorer_vocab.json"])
def test_only_scoring_needs_the_recognizer(load_script, tmp_path, missing):
    _runtime_assets(tmp_path)
    for name in ("scorer.onnx", "scorer_vocab.json"):
        if name != missing:
            (tmp_path / "blue_v3" / name).touch()

    assets = load_script("performance").runtime_path({"vector_estimator": tmp_path / "model.tar.gz"}, None)

    with pytest.raises(SystemExit, match="extract.*ZIP") as exc:
        load_script("accuracy").Recognizer(assets)
    assert missing in str(exc.value)


def test_live_duration_and_text_control_the_guidance_inputs(load_script, monkeypatch):
    performance = load_script("performance")
    monkeypatch.setattr(performance, "tensor", lambda value: value)
    pipeline = performance.Pipeline.__new__(performance.Pipeline)
    pipeline.length = 4
    pipeline.speed = 2
    pipeline.style_dp = np.ones((1, 8, 16))
    pipeline.styles = np.zeros((2, 1, 50, 256))
    pipeline.keys = np.zeros_like(pipeline.styles)
    pipeline.unconditional = np.full((1, 4, 256), -1.0, np.float32)
    pipeline.rope = np.arange(4 * 64 * 4).reshape(4, 64, 4)
    pipeline.times = np.zeros((8, 1, 1, 64))
    pipeline.duration = Mock()
    pipeline.duration.run.return_value = [np.array([0.2], np.float32)]
    pipeline.encoder = Mock()
    pipeline.encoder.run.return_value = [np.full((1, 256, 3), 7, np.float32)]

    sentence = pipeline.prepare([8, 1, 5], seed=11)
    latent, text, _, _, latent_mask, text_mask, _, positions = pipeline.inputs(sentence)

    for graph in (pipeline.duration, pipeline.encoder):
        np.testing.assert_array_equal(graph.run.call_args.args[1]["text_ids"], [[8, 1, 5]])
    assert sentence.frames == 2  # 0.1 seconds, rounded up to two complete frames.
    np.testing.assert_array_equal(text[0, 0, :, 0], [7, 7, 7, 0])
    assert np.all(text[1] == -1)
    np.testing.assert_array_equal(latent_mask[0].ravel(), [1, 1, 0, 0])
    np.testing.assert_array_equal(text_mask[0].ravel(), [1, 1, 1, 0])
    np.testing.assert_array_equal(positions[0, 0], np.concatenate((pipeline.rope[1], pipeline.rope[2])).T)
    np.testing.assert_array_equal(latent[0], latent[1])
    assert not latent[:, :, 2:].any()
    with pytest.raises(ValueError, match="text tokens"):
        pipeline.prepare([1] * 5, seed=11)
    pipeline.duration.run.return_value = [np.array([1.0], np.float32)]
    with pytest.raises(ValueError, match="Predicted"):
        pipeline.prepare([1], seed=11)


def test_guidance_updates_only_valid_frames_and_decoding_ignores_padding(load_script, monkeypatch):
    performance = load_script("performance")
    latent = np.zeros((1, 2, 144), np.float32)
    mask = np.array([[[1], [0]]], np.float32)
    sentence = performance.Sentence(1, latent, mask, np.empty(0), np.empty(0), np.empty(0))
    velocity = np.stack((np.full_like(latent, 2), np.ones_like(latent)))
    pipeline = performance.Pipeline.__new__(performance.Pipeline)
    pipeline.length = 2
    pipeline.vocoder = Mock()
    monkeypatch.setattr(performance, "tensor", lambda value: value)
    # A peak on a padded frame must not attenuate the valid audio.
    wave = np.repeat([0.5, 2.0], performance.SAMPLES_PER_FRAME)
    monkeypatch.setattr(performance, "output_array", lambda result: wave)

    for _ in range(8):
        sentence.update(velocity)
    output = performance.limit_peak(pipeline.decode(sentence))

    assert sentence.step == 8
    np.testing.assert_array_equal(sentence.latent[0, :, 0], [5, 0])
    assert output.shape == (3072,)
    assert np.all(output == 0.5)


def test_throughput_counts_only_complete_audio_in_the_measured_cycles(load_script, monkeypatch):
    performance = load_script("performance")
    monitor = Mock()
    monitor.running.return_value = False
    monkeypatch.setitem(sys.modules, "pyneat", SimpleNamespace(TelemetryMonitor=lambda: monitor))
    samples = (size for size in [100, 100, 1, 2, 3, 4, 100])
    monkeypatch.setattr(performance, "completed_audio", lambda *_: samples)
    monkeypatch.setattr(performance, "time", SimpleNamespace(perf_counter=iter([10, 11, 12]).__next__))
    monkeypatch.setattr(performance, "MIN_DURATION_S", 1)
    monkeypatch.setattr(performance, "MEASURED_SENTENCES", 3)

    result = performance.measure_throughput(None, [[1], [2]])

    assert (result.sentences, result.samples, result.seconds) == (4, 10, 2)
    assert result.telemetry is monitor.stop.return_value
    monitor.start.assert_called_once()
    monitor.stop.assert_called_once()


def test_queued_steps_preserve_prompt_order_and_use_both_slots(load_script, monkeypatch):
    from collections import deque
    from contextlib import closing

    performance = load_script("performance")
    monkeypatch.setattr(performance, "output_array", lambda result: result)
    pending = deque()

    def prepare(ids, seed):
        latent = np.zeros((1, 1, 1), np.float32)
        return performance.Sentence(ids[0], latent, np.ones_like(latent), np.empty(0), np.empty(0), np.empty(0))

    def push(sentence):
        pending.append(np.array([sentence.frames, 1], np.float32))
        return True

    def decode(sentence):
        assert sentence.step == 8
        assert sentence.latent.item() == 4 * sentence.frames - 3
        return np.ones(sentence.frames, np.float32)

    pipeline = SimpleNamespace(
        prepare=prepare, inputs=lambda sentence: sentence, decode=decode,
        vector=SimpleNamespace(push=push, pull=lambda timeout: pending.popleft()),
    )
    prompts = [[1], [3], [2], [4], [6]]

    with closing(performance.completed_audio(pipeline, prompts)) as audio:
        counts = [next(audio) for _ in range(10)]

    assert counts == [1, 3, 2, 4, 6] * 2


def test_performance_pins_unique_single_chunk_prompts_by_length(load_script, tmp_path, monkeypatch):
    performance = load_script("performance")
    texts = [*range(13, 0, -1), 2, 14]  # A second recording of prompt 2 and a two-chunk prompt.
    rows = [f"{text}\t{i}.wav\t{text}\tignored\tx\t1000\tMALE" for i, text in enumerate(texts)]
    (tmp_path / "test.tsv").write_text("\n".join(rows), encoding="utf-8")

    token = 7

    def chunks(text, assets):
        return [[1], [2]] if text == "14" else [[token] * int(text)]

    monkeypatch.setattr(performance, "english_chunks", chunks)
    expected = [[7] * length for length in [*range(1, 12), 13]]
    digest = hashlib.sha256(json.dumps(expected, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(performance, "PROMPT_SHA256", digest)
    assert performance.performance_prompts(tmp_path, tmp_path) == expected

    token = 8
    with pytest.raises(ValueError, match="FLEURS phoneme IDs changed"):
        performance.performance_prompts(tmp_path, tmp_path)
