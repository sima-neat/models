"""accuracy.py's scoring, the code that runs the model, and the published accuracy report."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from model_inputs import fleurs
from model_registry.model_tests import measured_shortfalls
from model_report.speech_transcript import STAGES, Step


def runtime_config(load_script) -> dict[str, Any]:
    """runtime_config.json of the w8a16 build profile, from surgery.py."""
    surgery = load_script("surgery")
    config = SimpleNamespace(
        decoder_hidden_size=640, num_decoder_layers=2, vocab_size=8193, durations=[0, 1, 2, 3, 4],
        blank_token_id=8192, max_symbols_per_step=10,
    )
    window = surgery.Window(left_seconds=10, chunk_seconds=2, right_seconds=2)
    return surgery.runtime_config(SimpleNamespace(config=config), window)


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_fleurs_recording(accuracy: dict[str, Any]) -> None:
    fleurs = accuracy["datasets"]["fleurs-en-us-test"]
    assert fleurs["evaluated_samples"] == fleurs["available_samples"]


def test_accuracy_scores_the_declared_sample_of_librispeech(accuracy: dict[str, Any], model_dir: Path) -> None:
    declared = yaml.safe_load((model_dir / "model.yaml").read_text(encoding="utf-8"))["accuracy"]["samples"]
    librispeech = accuracy["datasets"]["librispeech-val"]
    assert librispeech["evaluated_samples"] == min(declared, librispeech["available_samples"])
    assert librispeech["available_samples"] == 2939


def test_accuracy_scores_each_recording_with_the_shared_scorer(
    load_script, write_librispeech, tmp_path, monkeypatch, capsys
):
    accuracy = load_script("accuracy")
    folder = tmp_path / "audio/test"
    folder.mkdir(parents=True)
    rows = []
    for index, (name, text) in enumerate([("b.wav", "Hello, World."), ("a.wav", "Good morning")]):
        with wave.open(str(folder / name), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(bytes(1600 * 2))
        rows.append(f"{index}\t{name}\t{text}\t{text.lower()}\tx\t1600\tMALE")
    (tmp_path / "test.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    write_librispeech(tmp_path / "librispeech", {"1-2-0000.wav": ("IT'S DONE", np.zeros(1600, "<i2"))})
    # a.wav comes first: the recordings run in filename order, and LibriSpeech's after FLEURS's.
    heard = iter(["good morning", "hello there world", "it is done"])

    class Transcriber:
        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def transcribe(self, audio):
            assert len(audio) == 1600
            yield Step(next(heard), dict.fromkeys(STAGES, 0.0), 0.0)

    reported = {}

    def from_accuracy(datasets):
        # The report writer reads PyNeat's version, which a host lacks, so the test takes what the script hands it.
        reported.update(datasets)
        return SimpleNamespace(save=lambda _: None, document={"datasets": datasets})

    monkeypatch.setattr(accuracy, "Transcriber", Transcriber)
    monkeypatch.setattr(accuracy.model_report, "from_accuracy", from_accuracy)
    mpk = tmp_path / "encoder_mpk.tar.gz"
    mpk.write_bytes(b"encoder")
    (tmp_path / "runtime_config.json").write_text("{}")
    arguments = [
        "--mpk", f"model={mpk}", "--dataset", f"fleurs-en-us-test={tmp_path}",
        "--dataset", f"librispeech-val={tmp_path / 'librispeech'}", "--output", str(tmp_path),
    ]

    status = accuracy.main(arguments)

    result = reported["fleurs-en-us-test"]
    # One inserted word over four reference words, after both texts lose case and punctuation.
    assert result["metrics"]["wer"] == pytest.approx(0.25)
    assert set(result["metrics"]) == {"wer", "wer_as_written", "cer"}
    assert (result["split"], result["evaluated_samples"], result["available_samples"]) == ("test", 2, 2)
    assert result["details"]["inference_seconds"] >= 0
    # The normalization expands the contraction, so the LibriSpeech transcript matches as spoken.
    librispeech = reported["librispeech-val"]
    assert librispeech["metrics"]["wer"] == 0 and librispeech["metrics"]["wer_as_written"] > 0
    assert (librispeech["split"], librispeech["evaluated_samples"]) == ("test-other", 1)
    assert librispeech["available_samples"] == 1
    assert status == 0
    printed = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert printed["fleurs-en-us-test"] == {name: round(value, 4) for name, value in result["metrics"].items()}
    assert printed["librispeech-val"]["wer"] == 0

    # The cap applies to each dataset, and one with fewer recordings is scored whole.
    heard = iter(["good morning", "it is done"])
    assert accuracy.main([*arguments, "--limit", "1"]) == 0
    # A cap below 1 is refused before the model loads.
    with pytest.raises(SystemExit):
        accuracy.main([*arguments, "--limit", "0"])
    sampled = reported["fleurs-en-us-test"]
    assert (sampled["evaluated_samples"], sampled["available_samples"]) == (1, 2)
    assert reported["librispeech-val"]["evaluated_samples"] == 1


@pytest.mark.parametrize(
    ("values", "accepted"),
    [
        (["model=encoder.tar.gz"], True),
        (["encoder.tar.gz"], False),
        (["encoder=encoder.tar.gz"], False),
        (["model=encoder.tar.gz", "decoder=decoder.tar.gz"], False),
    ],
)
def test_parse_mpks_accepts_exactly_the_declared_component(load_script, values, accepted):
    accuracy = load_script("accuracy")

    if accepted:
        assert accuracy.parse_mpks(values) == Path("encoder.tar.gz")
    else:
        with pytest.raises(SystemExit, match="--mpk must name exactly model=<path>"):
            accuracy.parse_mpks(values)


@pytest.mark.parametrize("valid", [1400, 395, 2])
def test_runtime_marks_padding_as_surgery_does(load_script, valid):
    accuracy, surgery = load_script("accuracy"), load_script("surgery")
    config = runtime_config(load_script)
    features = np.random.default_rng(valid).normal(size=(1, valid, 128)).astype(np.float32)

    inputs = accuracy.encoder_inputs(config, features)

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
    accuracy = load_script("accuracy")
    config = runtime_config(load_script)

    bounds = [accuracy.window_bounds(config, index, 480000) for index in (0, 1, 6, 14)]

    assert bounds == [(0, 0, 64000), (0, 32000, 96000), (32000, 192000, 256000), (288000, 448000, 480000)]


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
    accuracy = load_script("accuracy")
    config = runtime_config(load_script)
    windows, decoded = [], []

    def log_mel(raw, frontend):
        windows.append(len(raw))
        return np.zeros((1, len(raw) // 160, 128), np.float32)

    def encode(inputs):
        return np.arange(175, dtype=np.float32)[None, :, None]

    monkeypatch.setattr(accuracy, "log_mel", log_mel)
    monkeypatch.setattr(
        accuracy, "Decoder", lambda *_: SimpleNamespace(tokens=[1], step=lambda rows: decoded.append(rows[0, :, 0]))
    )
    transcriber = accuracy.Transcriber.__new__(accuracy.Transcriber)
    transcriber.config, transcriber.frontend = config, None
    transcriber.predictor = transcriber.joiner = None
    transcriber.tokenizer = SimpleNamespace(decode=lambda *_, **__: "Hello")
    transcriber.encode = encode

    texts = [step.text for step in transcriber.transcribe(np.zeros(samples, np.float32))]

    assert texts == ["Hello"] * len(windows_seen)
    assert windows == windows_seen
    # Each row covers 1,280 samples: a chunk is 25 rows, and it starts after the history the window holds.
    assert [(rows[0], len(rows)) for rows in decoded] == decoded_rows


def test_log_mel_matches_a_direct_transform_of_one_tone(load_script):
    pytest.importorskip("scipy")
    accuracy = load_script("accuracy")
    rng = np.random.default_rng(0)
    frontend = {
        "n_fft": 512, "hop_length": 160, "win_length": 400, "preemphasis": 0.97,
        "mel_filters": np.abs(rng.normal(size=(128, 257))).astype(np.float32),
        "window": np.hanning(400).astype(np.float32),
    }
    audio = rng.uniform(-0.5, 0.5, 3200).astype(np.float32)

    features = accuracy.log_mel(audio, frontend)

    emphasized = np.pad(np.concatenate((audio[:1], audio[1:] - 0.97 * audio[:-1])), 256)
    window = np.pad(frontend["window"], 56)
    power = [np.abs(np.fft.rfft(emphasized[start : start + 512] * window)) ** 2 for start in range(0, 3200, 160)]
    expected = np.log(np.array(power) @ frontend["mel_filters"].T + 2.0**-24)
    expected = (expected - expected.mean(axis=0)) / (expected.std(axis=0, ddof=1) + 1e-5)
    assert features.shape == (1, 20, 128) and features.dtype == np.float32
    np.testing.assert_allclose(features[0], expected, atol=1e-3, rtol=1e-3)


def test_log_mel_rejects_a_window_too_short_to_normalize(load_script):
    pytest.importorskip("scipy")
    accuracy = load_script("accuracy")

    with pytest.raises(ValueError, match="at least 320 samples"):
        accuracy.log_mel(np.zeros(319, np.float32), {"n_fft": 512, "hop_length": 160})


@pytest.mark.parametrize(
    ("values", "error"),
    [
        (np.zeros((1, 175, 640), np.float32), None),
        (np.zeros((175, 640, 1), np.float32), None),
        (np.zeros((1, 174, 640), np.float32), "does not hold the declared"),
        (np.full((1, 175, 640), np.nan, np.float32), "nonfinite"),
    ],
)
def test_encoded_rows_require_the_declared_size_and_finite_values(load_script, values, error):
    accuracy = load_script("accuracy")
    config = runtime_config(load_script)

    if error is None:
        assert accuracy.encoded_rows(config, values).shape == (1, 175, 640)
    else:
        with pytest.raises(RuntimeError, match=error):
            accuracy.encoded_rows(config, values)


def test_predictor_runs_only_after_a_token_that_is_not_blank(load_script):
    accuracy = load_script("accuracy")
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
    decoder = accuracy.Decoder(predictor, Joiner(), config)

    decoder.step(np.zeros((1, 2, 640), np.float32))

    assert decoder.tokens == [0, 1, 2]
    assert predictor.tokens == [3, 0, 1, 2]


def test_a_duration_past_the_chunk_carries_into_the_next_one(load_script):
    accuracy = load_script("accuracy")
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
    decoder = accuracy.Decoder(Predictor(), joiner, config)
    chunk = np.zeros((1, 2, 640), np.float32)

    decoder.step(chunk)
    skipped_after_first = decoder.skip
    decoder.step(chunk)
    calls_after_second = joiner.calls
    decoder.step(chunk)

    assert (skipped_after_first, calls_after_second) == (2, 1)
    assert decoder.tokens == [0, 0] and joiner.calls == 2


def test_runtime_files_are_found_beside_the_encoder_or_under_resources(load_script, tmp_path):
    accuracy = load_script("accuracy")
    compiled = tmp_path / "compiled/model"
    compiled.mkdir(parents=True)
    (compiled / "runtime_config.json").write_text("{}")
    mpk = compiled / "encoder_mpk.tar.gz"
    # The performance runner passes pinned resources, such as the license, which hold no runtime files.
    (tmp_path / "resources/licenses").mkdir(parents=True)

    found = [
        accuracy.runtime_directory(mpk, tmp_path / "resources"),
        # The accuracy runner passes the profile folder, whose model/ folder holds them.
        accuracy.runtime_directory(mpk, tmp_path / "compiled"),
        accuracy.runtime_directory(mpk),
    ]

    assert found == [compiled] * 3
    (compiled / "runtime_config.json").unlink()
    with pytest.raises(FileNotFoundError, match="runtime_config.json"):
        accuracy.runtime_directory(mpk, tmp_path / "resources")


def test_the_runtime_config_gives_25_encoder_rows_per_chunk_at_the_fleurs_sample_rate(load_script):
    config = runtime_config(load_script)
    rows_per_chunk = config["chunk_seconds"] * config["sample_rate"] // (config["hop_length"] * 8)

    assert (rows_per_chunk, math.prod(config["outputs"][0]["shape"])) == (25, 175 * 640)
    # The rate of the recordings both stages read.
    assert fleurs.SAMPLE_RATE == config["sample_rate"]
