"""accuracy.py's scoring, the frontend and decoder inference.py runs, and the published accuracy report."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_inputs import fleurs
from model_registry.model_tests import measured_shortfalls

CLASS_NAME = "FluidSpeechProVerbatim"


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


def bare_transcriber(inference: ModuleType, config: dict[str, Any]) -> Any:
    """The inference class with the runtime config and no package, CPU graphs or encoder."""
    transcriber = getattr(inference, CLASS_NAME).__new__(getattr(inference, CLASS_NAME))
    transcriber.config, transcriber.frontend = config, None
    transcriber.predictor = transcriber.joiner = None
    transcriber.runner = None
    return transcriber


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_fleurs_recording(accuracy: dict[str, Any]) -> None:
    fleurs = accuracy["datasets"]["fleurs-en-us-test"]
    assert fleurs["evaluated_samples"] == fleurs["available_samples"]
    assert fleurs["evaluated_samples"] == 647


def test_accuracy_scores_the_declared_sample_of_librispeech(accuracy: dict[str, Any], declared_sample_scored) -> None:
    declared_sample_scored(accuracy, "librispeech-val", available=2939)


@pytest.mark.parametrize("valid", [1400, 395, 2])
def test_runtime_marks_padding_as_surgery_does(load_script, valid):
    inference, surgery = load_script("inference"), load_script("surgery")
    config = runtime_config(load_script)
    features = np.random.default_rng(valid).normal(size=(1, valid, 128)).astype(np.float32)

    inputs = bare_transcriber(inference, config)._encoder_inputs(features)

    masks, bias = surgery.padding_inputs(surgery.Window(10, 2, 2), valid)
    assert {name: list(value.shape) for name, value in inputs.items()} == {
        port["name"]: port["shape"] for port in config["inputs"]
    }
    # The Model API takes each tensor channels last. With one channel the values keep their order.
    assert np.array_equal(inputs["padding_masks"].ravel(), masks.ravel())
    assert np.array_equal(inputs["attention_bias"].ravel(), bias.ravel())
    assert np.array_equal(inputs["features"][0, :valid, :, 0], features[0])
    assert not inputs["features"][0, valid:].any()


def test_windows_cover_a_recording_in_chunks_with_history_and_lookahead(load_script):
    inference = load_script("inference")
    transcriber = bare_transcriber(inference, runtime_config(load_script))
    audio = np.arange(480000, dtype=np.float32)

    windows = list(transcriber.audio_windows(audio))

    assert len(windows) == 15
    bounds = [(int(windows[index][0]), int(windows[index][-1]) + 1) for index in (0, 1, 6, 14)]
    assert bounds == [(0, 64000), (0, 96000), (32000, 256000), (288000, 480000)]


def test_a_recording_shorter_than_two_hops_is_padded_to_normalize(load_script):
    inference = load_script("inference")
    transcriber = bare_transcriber(inference, runtime_config(load_script))

    (window,) = transcriber.audio_windows(np.ones(100, np.float32))

    assert len(window) == 320 and window[:100].all() and not window[100:].any()


@pytest.mark.parametrize(
    ("samples", "windows_seen", "decoded_rows"),
    [
        # 5 s: two whole chunks and a last one of 1 s.
        (80000, [64000, 80000, 80000], [(0, 25), (25, 25), (50, 13)]),
        # One sample past a row boundary: the 208 feature frames fill 26 rows, so row 26 is padding.
        (33281, [33281, 33281], [(0, 25), (25, 1)]),
    ],
)
def test_transcribe_decodes_only_the_valid_rows_of_each_new_chunk(
    load_script, monkeypatch, samples, windows_seen, decoded_rows
):
    inference = load_script("inference")
    model = getattr(inference, CLASS_NAME)
    windows, decoded = [], []

    def log_mel(raw, frontend):
        windows.append(len(raw))
        return np.zeros((1, len(raw) // 160, 128), np.float32)

    monkeypatch.setattr(model, "log_mel", staticmethod(log_mel))
    monkeypatch.setattr(
        inference, "_Decoder", lambda *_: SimpleNamespace(tokens=[1], step=lambda rows: decoded.append(rows[0, :, 0]))
    )
    transcriber = bare_transcriber(inference, runtime_config(load_script))
    transcriber.tokenizer = SimpleNamespace(decode=lambda *_, **__: "Hello")
    transcriber.encode = lambda inputs: np.arange(175, dtype=np.float32)[None, :, None]

    texts = list(transcriber.transcribe(np.zeros(samples, np.float32)))

    assert texts == ["Hello"] * len(windows_seen)
    assert windows == windows_seen
    # Each row covers 1,280 samples: a chunk is 25 rows, and it starts after the history the window holds.
    assert [(rows[0], len(rows)) for rows in decoded] == decoded_rows


def test_log_mel_matches_a_direct_transform_of_one_tone(load_script):
    pytest.importorskip("scipy")
    model = getattr(load_script("inference"), CLASS_NAME)
    rng = np.random.default_rng(0)
    frontend = {
        "n_fft": 512,
        "hop_length": 160,
        "win_length": 400,
        "preemphasis": 0.97,
        "mel_filters": np.abs(rng.normal(size=(128, 257))).astype(np.float32),
        "window": np.hanning(400).astype(np.float32),
    }
    audio = rng.uniform(-0.5, 0.5, 3200).astype(np.float32)

    features = model.log_mel(audio, frontend)

    emphasized = np.pad(np.concatenate((audio[:1], audio[1:] - 0.97 * audio[:-1])), 256)
    window = np.pad(frontend["window"], 56)
    power = [np.abs(np.fft.rfft(emphasized[start : start + 512] * window)) ** 2 for start in range(0, 3200, 160)]
    expected = np.log(np.array(power) @ frontend["mel_filters"].T + 2.0**-24)
    expected = (expected - expected.mean(axis=0)) / (expected.std(axis=0, ddof=1) + 1e-5)
    assert features.shape == (1, 20, 128) and features.dtype == np.float32
    np.testing.assert_allclose(features[0], expected, atol=1e-3, rtol=1e-3)


def test_predictor_runs_only_after_a_token_that_is_not_blank(load_script):
    inference = load_script("inference")
    config = dict(blank_token_id=3, max_symbols_per_step=10, predictor_state_shape=[2, 1, 640])

    class Predictor:
        def __init__(self):
            self.tokens = []

        def run(self, _, inputs):
            self.tokens.append(int(inputs["token"].item()))
            return np.zeros((1, 1, 640), np.float32), inputs["hidden"], inputs["cell"]

    class Joiner:
        def __init__(self):
            self.decisions = iter([0, 1, 3, 2, 3])

        def run(self, _, inputs):
            output = np.zeros((1, 1, 4), np.float32)
            output[..., next(self.decisions)] = 1
            return [output, np.array([[[1.0, 0.0, 0.0, 0.0, 0.0]]], np.float32)]

    predictor = Predictor()
    decoder = inference._Decoder(predictor, Joiner(), config)

    decoder.step(np.zeros((1, 2, 640), np.float32))

    assert decoder.tokens == [0, 1, 2]
    assert predictor.tokens == [3, 0, 1, 2]


def test_a_duration_past_the_chunk_carries_into_the_next_one(load_script):
    inference = load_script("inference")
    config = dict(blank_token_id=1, max_symbols_per_step=10, predictor_state_shape=[2, 1, 640])

    class Predictor:
        def run(self, _, inputs):
            return np.zeros((1, 1, 640), np.float32), inputs["hidden"], inputs["cell"]

    class Joiner:
        calls = 0

        def run(self, _, inputs):
            self.calls += 1
            # Token 0 with a duration of four rows.
            return [np.array([[[1.0, 0.0]]], np.float32), np.array([[[0.0, 0.0, 0.0, 0.0, 1.0]]], np.float32)]

    joiner = Joiner()
    decoder = inference._Decoder(Predictor(), joiner, config)
    chunk = np.zeros((1, 2, 640), np.float32)

    decoder.step(chunk)
    skipped_after_first = decoder.skip
    decoder.step(chunk)
    calls_after_second = joiner.calls
    decoder.step(chunk)

    assert (skipped_after_first, calls_after_second) == (2, 1)
    assert decoder.tokens == [0, 0] and joiner.calls == 2


def test_the_runtime_config_gives_25_encoder_rows_per_chunk_at_the_fleurs_sample_rate(load_script):
    config = runtime_config(load_script)
    rows_per_chunk = config["chunk_seconds"] * config["sample_rate"] // (config["hop_length"] * 8)

    assert (rows_per_chunk, math.prod(config["outputs"][0]["shape"])) == (25, 175 * 640)
    # The rate of the recordings both stages read, and the rate the inference class accepts.
    assert fleurs.SAMPLE_RATE == config["sample_rate"] == getattr(load_script("inference"), CLASS_NAME).SAMPLE_RATE_HZ


def test_baseline_scores_with_the_accuracy_stage_and_the_fp32_graphs(load_script, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    baseline, accuracy = load_script("baseline_accuracy"), load_script("accuracy")
    assert issubclass(baseline.FP32Transcriber, getattr(load_script("inference"), CLASS_NAME))
    config = runtime_config(load_script)
    opened, predicted = [], []

    class Encoder:
        def get_inputs(self):
            # The ONNX graph takes each tensor channels first.
            return [SimpleNamespace(name=port["name"], shape=[1, 1, *port["shape"][1:3]]) for port in config["inputs"]]

        def run(self, _, feeds):
            assert {name: value.shape for name, value in feeds.items()} == {
                port["name"]: (1, 1, *port["shape"][1:3]) for port in config["inputs"]
            }
            return [np.zeros((1, 175, 640), np.float32)]

    def open_session(path: Path) -> Any:
        opened.append(path.name)
        session = Encoder() if path.name == "model.onnx" else SimpleNamespace()
        session.get_providers = lambda: ["CPUExecutionProvider"]
        return session

    def predict(transcriber, name, dataset_dir, recordings):
        inputs = transcriber._encoder_inputs(np.zeros((1, 10, 128), np.float32))
        predicted.append((transcriber.encode(inputs).shape, name, dataset_dir, recordings))
        return ["hello"], 1.0

    recording = SimpleNamespace(filename="a.wav", transcription="Hello")
    monkeypatch.setattr(baseline.onnx_baseline, "open_session", open_session)
    monkeypatch.setattr(baseline.FP32Transcriber, "_load_assets", classmethod(lambda cls, path: (config, {}, None)))
    monkeypatch.setattr(accuracy, "load_dataset", lambda name, dataset_dir, limit: ([recording], 1))
    monkeypatch.setattr(accuracy, "predict", predict)
    converted = tmp_path / "converted"
    converted.mkdir()
    for graph in ("model.onnx", "predictor.onnx", "joiner.onnx"):
        (converted / graph).touch()
    output = tmp_path / "results"

    status = baseline.main(
        [
            "--model-dir",
            str(converted),
            "--dataset",
            f"fleurs-en-us-test={tmp_path}",
            "--dataset",
            f"librispeech-val={tmp_path}",
            "--output",
            str(output),
        ]
    )

    assert status == 0
    # The FP32 encoder and decoder graphs, not the int8 CPU decoder the package ships.
    assert opened == ["model.onnx", "predictor.onnx", "joiner.onnx"]
    assert predicted == [
        ((1, 175, 640), "fleurs-en-us-test", tmp_path, [recording]),
        ((1, 175, 640), "librispeech-val", tmp_path, [recording]),
    ]
    report = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    assert list(report["datasets"]) == ["fleurs-en-us-test", "librispeech-val"]
    assert report["datasets"]["librispeech-val"]["evaluated_samples"] == 1
    fleurs_reference, librispeech_reference = report["reference_metrics"]
    assert librispeech_reference["dataset"] == {"id": "librispeech", "split": "test-other"}
    assert librispeech_reference["metrics"]["wer"] == 0
    # Aggregates only: no transcripts or references reach the report.
    assert "Hello" not in json.dumps(report)
