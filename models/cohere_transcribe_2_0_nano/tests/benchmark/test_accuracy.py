"""accuracy.py's scoring, the code that runs the model, and the published accuracy report."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_inputs import fleurs, librispeech
from model_registry.model_tests import measured_shortfalls
from model_report.speech_transcript import STAGES, Step

# The feature extractor settings of the pinned processor_config.json that the clip split reads.
SPLIT = {"sampling_rate": 16000, "max_audio_clip_s": 35, "overlap_chunk_second": 5}
# The pinned processor_config.json's prompt_template.
PROMPT_TEMPLATE = [
    "▁",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|{transcript_mode}|>",
    "<|{language}|>",
]


def runtime_config(load_script) -> dict[str, Any]:
    """runtime_config.json of the w8a16 build profile, from surgery.py."""
    surgery = load_script("surgery")
    clip = surgery.Clip(mel_frames=3500, state_size=8192)
    steps = surgery.Decoder(layers=4, heads=8, key_value_heads=4, head_size=128, max_tokens=512, vocabulary=16384)
    return surgery.runtime_config(clip, steps, {"decoder_start_token_id": 13764, "eos_token_id": 3})


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_fleurs_recording(accuracy: dict[str, Any]) -> None:
    fleurs = accuracy["datasets"]["fleurs-en-us-test"]
    assert fleurs["evaluated_samples"] == fleurs["available_samples"] == 647


def test_accuracy_scores_the_declared_sample_of_librispeech(accuracy: dict[str, Any], declared_sample_scored) -> None:
    declared_sample_scored(accuracy, "librispeech-val", available=2939)


@pytest.mark.parametrize("limit", [None, 3])
def test_accuracy_scores_each_dataset_with_the_shared_scorer(
    load_script, write_marked_fleurs, write_librispeech, tmp_path, monkeypatch, capsys, limit
):
    accuracy = load_script("accuracy")
    write_marked_fleurs(tmp_path / "fleurs", {"a.wav": "Good morning", "b.wav": "Hello, World."})
    write_librispeech(
        tmp_path / "librispeech",
        {
            f"1-2-{index:04d}.wav": (text, np.zeros(16000, "<i2"))
            for index, text in enumerate(["IT'S DONE", "GOOD NIGHT", "SEE YOU", "CLOSE THE DOOR"])
        },
    )
    # The seeded draw of three skips the third LibriSpeech recording and leaves both FLEURS recordings.
    transcripts = ["it is done", "good night", "see you", "close the door"]
    if limit is not None:
        del transcripts[2]
    heard = iter(["good morning", "hello there world", *transcripts])
    languages = []

    class Transcriber:
        def __init__(self, mpk, package, language):
            languages.append(language)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def transcribe(self, audio):
            assert len(audio) == 16000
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
        "--mpk",
        f"model={mpk}",
        "--dataset",
        f"fleurs-en-us-test={tmp_path / 'fleurs'}",
        "--dataset",
        f"librispeech-val={tmp_path / 'librispeech'}",
        "--output",
        str(tmp_path),
    ]
    if limit is not None:
        arguments.extend(["--limit", str(limit)])

    status = accuracy.main(arguments)

    result = reported["fleurs-en-us-test"]
    # One inserted word over four reference words, after both texts lose case and punctuation.
    assert result["metrics"]["wer"] == pytest.approx(0.25)
    assert set(result["metrics"]) == {"wer", "wer_as_written", "cer"}
    assert (result["split"], result["evaluated_samples"], result["available_samples"]) == ("test", 2, 2)
    assert result["details"]["inference_seconds"] >= 0
    libri = reported["librispeech-val"]
    assert (libri["split"], libri["evaluated_samples"], libri["available_samples"]) == (
        "test-other",
        len(transcripts),
        4,
    )
    # The contraction in IT'S DONE matches "it is done" after normalization.
    assert libri["metrics"]["wer"] == 0 and libri["metrics"]["wer_as_written"] > 0
    assert status == 0 and languages == ["en"]
    printed = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert printed == {
        name: {key: round(value, 4) for key, value in entry["metrics"].items()} for name, entry in reported.items()
    }


@pytest.mark.parametrize(
    "extra",
    [
        ["--dataset", "unknown=path"],
        ["--dataset", "librispeech-val="],
        ["--dataset", "fleurs-en-us-test=other"],
        ["--limit", "0"],
    ],
)
def test_accuracy_rejects_bad_datasets_and_limits_before_loading_the_model(load_script, extra):
    accuracy = load_script("accuracy")
    arguments = ["--mpk", "model=missing", "--dataset", "fleurs-en-us-test=path", "--output", "unused"]

    with pytest.raises(SystemExit) as error:
        accuracy.main([*arguments, *extra])

    assert error.value.code == 2


@pytest.mark.parametrize(
    ("dataset", "split", "filename", "reference", "available"),
    [
        ("fleurs-en-us-test", "test", "sample.wav", "Sentence.", 1),
        ("librispeech-val", "test-other", "1-2-0001.wav", "SENTENCE", 2),
    ],
)
def test_fp32_baseline_scores_the_converted_graphs(
    load_script,
    tmp_path,
    monkeypatch,
    write_silent_fleurs,
    write_librispeech,
    dataset,
    split,
    filename,
    reference,
    available,
):
    baseline = load_script("fp32_baseline_accuracy")
    model = tmp_path / "converted/model.onnx"
    model.parent.mkdir()
    model.touch()
    output = tmp_path / "baseline.json"
    if dataset == "fleurs-en-us-test":
        write_silent_fleurs(tmp_path, {"sample.wav": 1})
    else:
        # A seeded sample of one from two picks the second recording.
        audio = np.zeros(16000, "<i2")
        write_librispeech(tmp_path, {"1-2-0000.wav": ("FIRST", audio), "1-2-0001.wav": ("SENTENCE", audio)})

    def initialize(self, graphs, threads, language):
        assert graphs == {"model": model, "decoder": model.with_name("decoder.onnx")}
        assert language == "en"
        self.runner = None

    def transcribe(self, audio):
        assert len(audio) == 16000
        yield Step("sentence inserted", dict.fromkeys(STAGES, 0.0), 0.0)

    monkeypatch.setattr(baseline.FP32Transcriber, "__init__", initialize)
    monkeypatch.setattr(baseline.FP32Transcriber, "transcribe", transcribe)
    arguments = ["--model", str(model), "--dataset", f"{dataset}={tmp_path}", "--output", str(output), "--limit", "1"]

    assert baseline.main(arguments) == 0

    result = json.loads(output.read_text())
    assert (result["dataset"], result["split"], result["precision"]) == (dataset, split, "fp32")
    assert (result["evaluated_samples"], result["available_samples"]) == (1, available)
    assert result["transcripts"] == [{"file": filename, "reference": reference, "transcript": "sentence inserted"}]
    # One inserted word after the shared English normalization strips punctuation and case.
    assert result["metrics"]["wer"] == 1.0
    assert set(result["metrics"]) == {"wer", "wer_as_written", "cer"}


def test_fp32_encoder_feeds_every_input_channels_first(load_script):
    baseline = load_script("fp32_baseline_accuracy")
    inputs = {
        "features": np.arange(6, dtype=np.float32).reshape(1, 3, 2, 1),
        "padding_masks": np.array([1, 1, 0], np.float32).reshape(1, 3, 1, 1),
        "attention_bias": np.array([0, -10000], np.float32).reshape(1, 1, 2, 1),
    }
    ports = [SimpleNamespace(name=name, shape=value.transpose(0, 3, 1, 2).shape) for name, value in inputs.items()]
    states = np.arange(8, dtype=np.float32).reshape(1, 2, 4)

    def run(outputs, feeds):
        assert feeds.keys() == inputs.keys()
        for name, value in inputs.items():
            np.testing.assert_array_equal(feeds[name], value.transpose(0, 3, 1, 2))
        return [states.ravel()]

    transcriber = baseline.FP32Transcriber.__new__(baseline.FP32Transcriber)
    transcriber.config = {"outputs": [{"shape": states.shape}]}
    transcriber.encoder = SimpleNamespace(get_inputs=lambda: ports, run=run)

    np.testing.assert_array_equal(transcriber.encode(inputs), states)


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


@pytest.mark.parametrize("valid", [3500, 995, 2])
def test_runtime_marks_padding_as_surgery_does(load_script, valid):
    accuracy, surgery = load_script("accuracy"), load_script("surgery")
    config = runtime_config(load_script)
    features = np.random.default_rng(valid).normal(size=(valid, 128)).astype(np.float32)

    inputs = accuracy.encoder_inputs(config, features)

    masks, bias = surgery.padding_inputs(surgery.Clip(mel_frames=3500, state_size=8192), valid)
    assert {name: list(value.shape) for name, value in inputs.items()} == {
        port["name"]: port["shape"] for port in config["inputs"]
    }
    # The Model API takes each tensor channels last. With one channel the values keep their order.
    assert np.array_equal(inputs["padding_masks"].ravel(), masks.ravel())
    assert np.array_equal(inputs["attention_bias"].ravel(), bias.ravel())
    assert np.array_equal(inputs["features"][0, :valid, :, 0], features)
    assert not inputs["features"][0, valid:].any()


@pytest.mark.parametrize(
    ("seconds", "quiet", "bounds"),
    [
        # Up to one clip stays whole.
        (35, [], [(0, 560000)]),
        # Each clip ends where the quietest stretch of its last 5 s starts, and the next clip starts there.
        (80, [33.0, 64.0], [(0, 528000), (528000, 1024000), (1024000, 1280000)]),
        # The 49 candidate windows start at 30.0 through 34.8 seconds. A dip at 34.9 is outside the search.
        (36, [34.8], [(0, 556800), (556800, 576000)]),
        (36, [34.9], [(0, 480000), (480000, 576000)]),
        # A recording without a quiet stretch splits at the first one of the search.
        (36, None, [(0, 480000), (480000, 576000)]),
    ],
)
def test_long_recordings_split_at_the_quietest_stretch_before_each_clip_ends(load_script, seconds, quiet, bounds):
    accuracy = load_script("accuracy")
    audio = np.ones(seconds * 16000, np.float32)
    for second in quiet or []:
        audio[int(second * 16000) : int(second * 16000) + 1600] = 0.01

    assert accuracy.clip_bounds(audio, SPLIT) == bounds


@pytest.mark.parametrize(("language", "separator"), [("en", " "), ("ja", "")])
def test_transcribe_decodes_each_clip_and_joins_its_texts(load_script, monkeypatch, language, separator):
    accuracy = load_script("accuracy")
    config = runtime_config(load_script)
    clips, decoded = [], []

    def log_mel(raw, frontend):
        clips.append(len(raw))
        return np.zeros((len(raw) // 160, 128), np.float32)

    monkeypatch.setattr(accuracy, "log_mel", log_mel)
    transcriber = accuracy.Transcriber.__new__(accuracy.Transcriber)
    transcriber.config, transcriber.frontend, transcriber.language = config, SPLIT, language
    transcriber.encode = lambda inputs: np.zeros(config["outputs"][0]["shape"], np.float32)
    transcriber.decoder = SimpleNamespace(decode=lambda states, rows: decoded.append(rows) or [len(decoded)])
    transcriber.tokenizer = SimpleNamespace(decode=lambda tokens, **_: f" clip{tokens[0]} ")

    texts = [step.text for step in transcriber.transcribe(np.ones(80 * 16000, np.float32))]

    assert clips == [480000, 480000, 320000]
    # 3,000 log-mel frames fill 375 encoded rows and 2,000 fill 250.
    assert decoded == [375, 375, 250]
    assert texts == ["clip1", f"clip1{separator}clip2", f"clip1{separator}clip2{separator}clip3"]


class StepSession:
    """A decoder step that records what it is fed and answers with scripted next tokens."""

    def __init__(self, config, answers):
        self.config, self.answers, self.fed = config, iter(answers), []

    def run(self, _, inputs):
        position = int(inputs["position"][0])
        self.fed.append((int(inputs["token"][0, 0]), position, np.flatnonzero(inputs["self_bias"] == 0).tolist()))
        logits = np.zeros((1, 16), np.float32)
        logits[0, next(self.answers, 0)] = 1
        keys = np.full([*self.config["key_cache_shape"][:3], 1], position + 1, np.float32)
        values = np.full([*self.config["value_cache_shape"][:2], 1, self.config["value_cache_shape"][3]], -position - 1)
        return logits, keys, values.astype(np.float32)


def step_config(layers, heads, head_size, max_tokens, rows):
    """A runtime configuration for a decoder with one key and value head per query head."""
    return {
        "masked_attention_bias": -10000.0,
        "eos_token_id": 3,
        "key_cache_shape": [layers, heads, head_size, max_tokens],
        "value_cache_shape": [layers, heads, max_tokens, head_size],
        "cross_keys_shape": [layers, heads, head_size, rows],
        "cross_values_shape": [layers, heads, rows, head_size],
    }


def test_decoder_feeds_the_prompt_then_each_greedy_token_until_the_end_token(load_script):
    accuracy = load_script("accuracy")
    config = step_config(layers=1, heads=2, head_size=4, max_tokens=8, rows=4)
    session = StepSession(config, [9, 9, 12, 7, 3])
    decoder = accuracy.Decoder(session, config, [1, 2])

    tokens = decoder.decode(np.zeros((1, 4, 16), np.float32), 3)

    # The first prompt token's logits are not read: the second prompt token follows it.
    assert tokens == [9, 12, 7]
    assert [token for token, _, _ in session.fed] == [1, 2, 9, 12, 7]
    # Each step attends to the cache slots written before it.
    assert [visible for _, _, visible in session.fed] == [[], [0], [0, 1], [0, 1, 2], [0, 1, 2, 3]]


def test_decoder_stops_at_the_longest_sequence_with_the_prompt(load_script):
    accuracy = load_script("accuracy")
    config = step_config(layers=1, heads=2, head_size=4, max_tokens=5, rows=4)
    session = StepSession(config, [8] * 10)

    tokens = accuracy.Decoder(session, config, [1, 2]).decode(np.zeros((1, 4, 16), np.float32), 4)

    assert tokens == [8, 8, 8] and len(session.fed) == 4


def test_cross_attention_bias_masks_the_rows_past_the_audio(load_script):
    accuracy = load_script("accuracy")
    config = step_config(layers=1, heads=2, head_size=4, max_tokens=4, rows=5)
    seen = []

    class Session:
        def run(self, _, inputs):
            seen.append(inputs["cross_bias"].ravel().tolist())
            logits = np.zeros((1, 4), np.float32)
            logits[0, 3] = 1
            return logits, np.zeros((1, 2, 4, 1), np.float32), np.zeros((1, 2, 1, 4), np.float32)

    accuracy.Decoder(Session(), config, [1]).decode(np.zeros((1, 5, 16), np.float32), 2)

    assert seen == [[0, 0, -10000, -10000, -10000]]


def test_cross_attention_inputs_split_each_layers_keys_then_values_per_head(load_script):
    accuracy = load_script("accuracy")
    config = step_config(layers=2, heads=2, head_size=3, max_tokens=4, rows=5)
    states = np.arange(5 * 2 * 2 * 2 * 3, dtype=np.float32).reshape(1, 5, 24)

    keys, values = accuracy.cross_attention_inputs(config, states)

    # Row r of layer l holds its keys in values 12l to 12l + 5 and its values in 12l + 6 to 12l + 11, head by head.
    assert keys.shape == (2, 2, 3, 5) and values.shape == (2, 2, 5, 3)
    assert keys[1, 0, :, 2].tolist() == states[0, 2, 12:15].tolist()
    assert values[1, 1, 2].tolist() == states[0, 2, 21:24].tolist()
    assert keys.flags.c_contiguous and values.flags.c_contiguous


def test_prompt_tokens_fill_the_template_and_reject_an_unknown_language(load_script, tmp_path):
    accuracy = load_script("accuracy")
    processor = {"prompt_template": PROMPT_TEMPLATE, "prompt_slots": {"language": {"values": ["en", "ja"]}}}
    (tmp_path / "processor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    vocabulary = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|ja|>"]
    tokenizer = SimpleNamespace(token_to_id={token: index * 2 for index, token in enumerate(vocabulary)}.get)

    assert accuracy.prompt_tokens(tmp_path, tokenizer, "ja") == [0, 2, 4, 6, 8, 10]
    with pytest.raises(ValueError, match="lacks a token"):
        accuracy.prompt_tokens(tmp_path, tokenizer, "en")
    with pytest.raises(ValueError, match="transcribes none of de"):
        accuracy.prompt_tokens(tmp_path, tokenizer, "de")


def test_log_mel_matches_a_direct_transform_of_one_tone(load_script):
    pytest.importorskip("scipy")
    accuracy = load_script("accuracy")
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

    features = accuracy.log_mel(audio, frontend)

    emphasized = np.pad(np.concatenate((audio[:1], audio[1:] - 0.97 * audio[:-1])), 256)
    window = np.pad(frontend["window"], 56)
    power = [np.abs(np.fft.rfft(emphasized[start : start + 512] * window)) ** 2 for start in range(0, 3200, 160)]
    expected = np.log(np.array(power) @ frontend["mel_filters"].T + 2.0**-24)
    expected = (expected - expected.mean(axis=0)) / (expected.std(axis=0, ddof=1) + 1e-5)
    assert features.shape == (20, 128) and features.dtype == np.float32
    np.testing.assert_allclose(features, expected, atol=1e-3, rtol=1e-3)


def test_log_mel_rejects_a_clip_too_short_to_normalize(load_script):
    pytest.importorskip("scipy")
    accuracy = load_script("accuracy")

    with pytest.raises(ValueError, match="at least 320 samples"):
        accuracy.log_mel(np.zeros(319, np.float32), {"n_fft": 512, "hop_length": 160})


@pytest.mark.parametrize(
    ("values", "error"),
    [
        (np.zeros((1, 438, 8192), np.float32), None),
        (np.zeros((438, 8192, 1), np.float32), None),
        (np.zeros((1, 437, 8192), np.float32), "does not hold the declared"),
        (np.full((1, 438, 8192), np.nan, np.float32), "nonfinite"),
    ],
)
def test_encoded_rows_require_the_declared_size_and_finite_values(load_script, values, error):
    accuracy = load_script("accuracy")
    config = runtime_config(load_script)

    if error is None:
        assert accuracy.encoded_rows(config, values).shape == (1, 438, 8192)
    else:
        with pytest.raises(RuntimeError, match=error):
            accuracy.encoded_rows(config, values)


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


def test_the_runtime_config_holds_a_35_second_clip_at_the_shared_sample_rate(load_script):
    config = runtime_config(load_script)

    assert config["mel_frames"] * config["hop_length"] == 35 * config["sample_rate"]
    assert math.prod(config["outputs"][0]["shape"]) == 438 * 8192
    # The rate of the recordings both stages read.
    assert fleurs.SAMPLE_RATE == librispeech.SAMPLE_RATE == config["sample_rate"]
