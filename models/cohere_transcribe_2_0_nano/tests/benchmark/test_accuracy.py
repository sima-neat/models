"""Check Cohere transcription, the FP32 baseline, and the published accuracy report."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import wave
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from model_inputs import fleurs, librispeech
from model_registry.model_tests import measured_shortfalls
from model_report import speech_timing

# The feature extractor settings of the pinned processor_config.json that the clip split reads.
SPLIT = {"sampling_rate": 16_000, "max_audio_clip_s": 35, "overlap_chunk_second": 5}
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
    steps = surgery.Decoder(layers=4, heads=8, key_value_heads=4, head_size=128, max_tokens=512, vocabulary=16_384)
    return surgery.runtime_config(clip, steps, {"decoder_start_token_id": 13_764, "eos_token_id": 3})


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_fleurs_recording(accuracy: dict[str, Any]) -> None:
    fleurs = accuracy["datasets"]["fleurs-en-us-test"]
    assert fleurs["split"] == "test"
    assert fleurs["evaluated_samples"] == fleurs["available_samples"] == 647


def test_accuracy_scores_the_declared_sample_of_librispeech(accuracy: dict[str, Any], declared_sample_scored) -> None:
    assert accuracy["datasets"]["librispeech-val"]["split"] == "test-other"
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
            f"1-2-{index:04d}.wav": (text, np.full(16_000, round((index + 3) / 100 * 32768), "<i2"))
            for index, text in enumerate(["IT'S DONE", "GOOD NIGHT", "SEE YOU", "CLOSE THE DOOR"])
        },
    )
    # Each recording's amplitude identifies it even when the seeded sample skips a file.
    transcripts = ["good morning", "hello there world", "it is done", "good night", "see you", "close the door"]
    heard = []

    class Transcriber(accuracy.CohereTranscribe_2_0_Nano):
        def __init__(self, model_package_dir):
            assert (model_package_dir / "model/runtime_config.json").samefile(runtime)
            (archive,) = model_package_dir.glob("*_mpk.tar.gz")
            assert archive.samefile(mpk)
            self.runner = None

        def transcribe(self, audio, *, language, on_stage_end):
            assert len(audio) == 16_000 and language == "en"
            position = round(float(audio[0]) * 100)
            heard.append(position)
            yield "partial"
            yield transcripts[position - 1]

    monkeypatch.setattr(accuracy, "CohereTranscribe_2_0_Nano", Transcriber)
    pyneat = SimpleNamespace(__version__="0.6.2", build_info=lambda: {"version": "0.6.2"})
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    mpk = tmp_path / "encoder_mpk.tar.gz"
    mpk.write_bytes(b"encoder")
    profile = tmp_path / "profile" if limit is not None else tmp_path
    runtime = profile / "model/runtime_config.json"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("{}")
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
        arguments.extend(["--limit", str(limit), "--resources", str(profile)])

    status = accuracy.main(arguments)

    assert status == 0
    assert heard == ([1, 2, 3, 4, 5, 6] if limit is None else [1, 2, 3, 4, 6])
    reported = json.loads((tmp_path / "model-report.json").read_text())["datasets"]
    result = reported["fleurs-en-us-test"]
    # One inserted word over four reference words, after both texts lose case and punctuation.
    assert result["metrics"]["wer"] == pytest.approx(0.25)
    assert set(result["metrics"]) == {"wer", "wer_as_written", "cer"}
    assert (result["split"], result["evaluated_samples"], result["available_samples"]) == ("test", 2, 2)
    assert result["details"]["inference_seconds"] >= 0
    libri = reported["librispeech-val"]
    assert (libri["split"], libri["evaluated_samples"], libri["available_samples"]) == (
        "test-other",
        4 if limit is None else 3,
        4,
    )
    # The contraction in IT'S DONE matches "it is done" after normalization.
    assert libri["metrics"]["wer"] == 0 and libri["metrics"]["wer_as_written"] > 0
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
    pytest.importorskip("onnxruntime")
    baseline = load_script("baseline_accuracy")
    converted = tmp_path / "converted"
    converted.mkdir()
    for graph in ("model.onnx", "decoder.onnx"):
        (converted / graph).touch()
    output = tmp_path / "results"
    if dataset == "fleurs-en-us-test":
        write_silent_fleurs(tmp_path, {"sample.wav": 1})
    else:
        audio = np.zeros(16_000, "<i2")
        write_librispeech(tmp_path, {"1-2-0000.wav": ("FIRST", audio), "1-2-0001.wav": ("SENTENCE", audio)})

    # Keep the declared draw small. A seeded sample of one from two picks the second recording.
    parse_args = baseline.speech_baseline.parse_args

    def one_sample(*args):
        parsed = parse_args(*args)
        assert parsed.limits[dataset] == (None if dataset == "fleurs-en-us-test" else 1000)
        parsed.limits[dataset] = 1
        return parsed

    def transcribe(self, audio, *, language, on_stage_end):
        assert len(audio) == 16_000 and language == "en"
        yield "sentence inserted"

    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(baseline.speech_baseline, "parse_args", one_sample)
    monkeypatch.setattr(baseline.onnx_baseline, "open_session", lambda _: session)
    monkeypatch.setattr(baseline.FP32Transcriber, "_load_assets", staticmethod(lambda _: ({}, {}, {}, None)))
    monkeypatch.setattr(baseline.FP32Transcriber, "transcribe", transcribe)
    arguments = ["--model-dir", str(converted), "--dataset", f"{dataset}={tmp_path}", "--output", str(output)]

    assert baseline.main([*arguments, "--validate-only"]) == 0
    assert not output.exists()
    assert baseline.main(arguments) == 0

    result = json.loads((output / "reference.json").read_text())
    assert set(result["graphs"]) == {"model.onnx", "decoder.onnx"}
    samples = result["datasets"][dataset]
    assert (samples["evaluated_samples"], samples["available_samples"]) == (1, available)
    assert samples["sample_ids_sha256"] == hashlib.sha256(json.dumps([filename]).encode()).hexdigest()
    (entry,) = result["reference_metrics"]
    assert entry["dataset"]["split"] == split
    assert "FP32 ONNX encoder and decoder" in entry["conditions"]
    # One inserted word after English normalization strips punctuation and case.
    assert entry["metrics"]["wer"] == 1.0
    assert set(entry["metrics"]) == {"wer", "wer_as_written", "cer"}
    for report in ("reference.json", "reference-metrics.yaml"):
        content = (output / report).read_text()
        assert reference not in content and "sentence inserted" not in content


def test_fp32_encoder_feeds_every_input_channels_first(load_script):
    pytest.importorskip("onnxruntime")
    baseline = load_script("baseline_accuracy")
    inputs = {
        "features": np.arange(6, dtype=np.float32).reshape(1, 3, 2, 1),
        "padding_masks": np.array([1, 1, 0], np.float32).reshape(1, 3, 1, 1),
        "attention_bias": np.array([0, -10_000], np.float32).reshape(1, 1, 2, 1),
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
    "values",
    [
        ["encoder.tar.gz"],
        ["encoder=encoder.tar.gz"],
        ["model=encoder.tar.gz", "decoder=decoder.tar.gz"],
        ["model="],
    ],
)
def test_accuracy_requires_the_declared_component(load_script, values):
    accuracy = load_script("accuracy")
    arguments = [argument for value in values for argument in ("--mpk", value)]

    with pytest.raises(SystemExit, match="--mpk must name exactly model=<path>"):
        accuracy.main([*arguments, "--dataset", "fleurs-en-us-test=path", "--output", "unused"])


def test_cli_reads_pcm16_and_prints_only_the_final_transcript(load_script, tmp_path, monkeypatch, capsys):
    inference = load_script("inference")
    package = tmp_path / "package"
    (package / "model").mkdir(parents=True)
    mpk = package / "cohere_transcribe_2_0_nano_w8a16_mpk.tar.gz"
    mpk.touch()
    audio = tmp_path / "input.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(np.array([-32768, 0, 16_384], dtype="<i2").tobytes())

    def transcribe(self, samples, *, language):
        assert language == "ja"
        np.testing.assert_array_equal(samples, np.array([-1, 0, 0.5], np.float32))
        yield "今日"
        yield "今日は"

    model = inference.CohereTranscribe_2_0_Nano
    monkeypatch.setattr(model, "_load_assets", Mock(return_value=({}, {}, {}, None)))
    monkeypatch.setattr(model, "transcribe", transcribe)
    monkeypatch.setattr(inference, "ort", Mock())
    monkeypatch.setattr(inference, "pyneat", Mock())

    assert inference.main(["--model-package-dir", str(package), "--audio", str(audio), "--language", "ja"]) == 0

    model._load_assets.assert_called_once_with(package / "model")
    inference.pyneat.Model.assert_called_once_with(str(mpk))
    assert inference.ort.InferenceSession.call_args.args[0] == str(package / "model/decoder_cpu_int8.onnx")
    assert capsys.readouterr().out == "今日は\n"


@pytest.mark.parametrize("clip", [np.empty(0), np.ones(560_001), np.zeros((2, 400)), np.array([np.nan])])
def test_infer_requires_one_finite_mono_clip(load_script, clip):
    model = load_script("inference").CohereTranscribe_2_0_Nano
    transcriber = model.__new__(model)
    transcriber.config = runtime_config(load_script)
    transcriber.processor = {"prompt_template": ["<|en|>"], "prompt_slots": {"language": {"values": ["en"]}}}
    transcriber.tokenizer = SimpleNamespace(token_to_id={"<|en|>": 1}.get)

    with pytest.raises(ValueError, match="finite mono PCM"):
        transcriber.infer(clip)


@pytest.mark.parametrize("valid", [3500, 995, 2])
def test_runtime_marks_padding_as_surgery_does(load_script, valid):
    inference, surgery = load_script("inference"), load_script("surgery")
    config = runtime_config(load_script)
    features = np.random.default_rng(valid).normal(size=(valid, 128)).astype(np.float32)

    inputs = inference.encoder_inputs(config, features)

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
        (35, [], [(0, 560_000)]),
        # Each clip ends where the quietest stretch of its last 5 s starts, and the next clip starts there.
        (80, [33.0, 64.0], [(0, 528_000), (528_000, 1_024_000), (1_024_000, 1_280_000)]),
        # The 49 candidate windows start at 30.0 through 34.8 seconds. A dip at 34.9 is outside the search.
        (36, [34.8], [(0, 556_800), (556_800, 576_000)]),
        (36, [34.9], [(0, 480_000), (480_000, 576_000)]),
        # A recording without a quiet stretch splits at the first one of the search.
        (36, None, [(0, 480_000), (480_000, 576_000)]),
    ],
)
def test_long_recordings_split_at_the_quietest_stretch_before_each_clip_ends(load_script, seconds, quiet, bounds):
    inference = load_script("inference")
    audio = np.ones(seconds * 16_000, np.float32)
    for second in quiet or []:
        audio[int(second * 16_000) : int(second * 16_000) + 1600] = 0.01

    assert inference.clip_bounds(audio, SPLIT) == bounds


@pytest.mark.parametrize(("language", "separator"), [("en", " "), ("ja", "")])
def test_transcribe_decodes_each_clip_and_joins_its_texts(load_script, monkeypatch, language, separator):
    inference = load_script("inference")
    config = runtime_config(load_script)
    clips, decoded = [], []

    def log_mel(raw, frontend):
        clips.append(len(raw))
        return np.zeros((len(raw) // 160, 128), np.float32)

    monkeypatch.setattr(inference, "log_mel", log_mel)
    model = inference.CohereTranscribe_2_0_Nano
    transcriber = model.__new__(model)
    transcriber.config, transcriber.frontend = config, SPLIT
    transcriber.processor = {
        "prompt_template": ["<|{language}|>"],
        "prompt_slots": {"language": {"values": ["en", "ja"]}},
    }
    transcriber.encode = lambda inputs: np.zeros(config["outputs"][0]["shape"], np.float32)

    def decode(states, rows, prompt):
        assert prompt == ([1] if language == "en" else [2])
        decoded.append(rows)
        return [len(decoded)]

    transcriber.decoder = SimpleNamespace(decode=decode)
    transcriber.tokenizer = SimpleNamespace(
        token_to_id={"<|en|>": 1, "<|ja|>": 2}.get,
        decode=lambda tokens, **_: f" clip{tokens[0]} ",
    )
    audio = np.ones(80 * 16_000, np.float32)

    transcribe = partial(transcriber.transcribe, language=language)
    steps = list(speech_timing.timed_transcribe(transcribe)(audio))
    texts = [step.text for step in steps]

    assert all(list(step.stage_seconds) == ["features", "encoder", "decoder"] for step in steps)
    assert clips == [480_000, 480_000, 320_000]
    # 3,000 log-mel frames fill 375 encoded rows and 2,000 fill 250.
    assert decoded == [375, 375, 250]
    assert texts == ["clip1", f"clip1{separator}clip2", f"clip1{separator}clip2{separator}clip3"]
    assert list(transcriber.transcribe(audio[:100], language=language)) == ["clip4"]
    assert clips[-1] == 320 and decoded[-1] == 1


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
        "masked_attention_bias": -10_000.0,
        "eos_token_id": 3,
        "key_cache_shape": [layers, heads, head_size, max_tokens],
        "value_cache_shape": [layers, heads, max_tokens, head_size],
        "cross_keys_shape": [layers, heads, head_size, rows],
        "cross_values_shape": [layers, heads, rows, head_size],
    }


def test_decoder_feeds_the_prompt_then_each_greedy_token_until_the_end_token(load_script):
    inference = load_script("inference")
    config = step_config(layers=1, heads=2, head_size=4, max_tokens=8, rows=4)
    session = StepSession(config, [9, 9, 12, 7, 3])
    decoder = inference._Decoder(session, config)

    tokens = decoder.decode(np.zeros((1, 4, 16), np.float32), 3, [1, 2])

    # The first prompt token's logits are not read: the second prompt token follows it.
    assert tokens == [9, 12, 7]
    assert [token for token, _, _ in session.fed] == [1, 2, 9, 12, 7]
    # Each step attends to the cache slots written before it.
    assert [visible for _, _, visible in session.fed] == [[], [0], [0, 1], [0, 1, 2], [0, 1, 2, 3]]


def test_decoder_stops_at_the_longest_sequence_with_the_prompt(load_script):
    inference = load_script("inference")
    config = step_config(layers=1, heads=2, head_size=4, max_tokens=5, rows=4)
    session = StepSession(config, [8] * 10)

    tokens = inference._Decoder(session, config).decode(np.zeros((1, 4, 16), np.float32), 4, [1, 2])

    assert tokens == [8, 8, 8] and len(session.fed) == 4


def test_decoder_rejects_nonfinite_logits_before_choosing_a_token(load_script):
    inference = load_script("inference")
    config = step_config(layers=1, heads=2, head_size=4, max_tokens=4, rows=5)
    logits = np.array([[0, np.nan, 0, 1]], np.float32)
    session = Mock()
    session.run.return_value = (logits, np.zeros((1, 2, 4, 1), np.float32), np.zeros((1, 2, 1, 4), np.float32))

    with pytest.raises(RuntimeError, match="nonfinite logits"):
        inference._Decoder(session, config).decode(np.zeros((1, 5, 16), np.float32), 2, [1])


def test_cross_attention_bias_masks_the_rows_past_the_audio(load_script):
    inference = load_script("inference")
    config = step_config(layers=1, heads=2, head_size=4, max_tokens=4, rows=5)
    seen = []

    class Session:
        def run(self, _, inputs):
            seen.append(inputs["cross_bias"].ravel().tolist())
            logits = np.zeros((1, 4), np.float32)
            logits[0, 3] = 1
            return logits, np.zeros((1, 2, 4, 1), np.float32), np.zeros((1, 2, 1, 4), np.float32)

    inference._Decoder(Session(), config).decode(np.zeros((1, 5, 16), np.float32), 2, [1])

    assert seen == [[0, 0, -10_000, -10_000, -10_000]]


def test_cross_attention_inputs_split_each_layers_keys_then_values_per_head(load_script):
    inference = load_script("inference")
    config = step_config(layers=2, heads=2, head_size=3, max_tokens=4, rows=5)
    states = np.arange(5 * 2 * 2 * 2 * 3, dtype=np.float32).reshape(1, 5, 24)

    keys, values = inference.cross_attention_inputs(config, states)

    # Row r of layer l holds its keys in values 12l to 12l + 5 and its values in 12l + 6 to 12l + 11, head by head.
    assert keys.shape == (2, 2, 3, 5) and values.shape == (2, 2, 5, 3)
    assert keys[1, 0, :, 2].tolist() == states[0, 2, 12:15].tolist()
    assert values[1, 1, 2].tolist() == states[0, 2, 21:24].tolist()
    assert keys.flags.c_contiguous and values.flags.c_contiguous


def test_prompt_tokens_fill_the_template_and_reject_an_unknown_language(load_script):
    inference = load_script("inference")
    processor = {"prompt_template": PROMPT_TEMPLATE, "prompt_slots": {"language": {"values": ["en", "ja"]}}}
    vocabulary = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|ja|>"]
    tokenizer = SimpleNamespace(token_to_id={token: index * 2 for index, token in enumerate(vocabulary)}.get)

    assert inference.prompt_tokens(processor, tokenizer, "ja") == [0, 2, 4, 6, 8, 10]
    with pytest.raises(ValueError, match="lacks a token"):
        inference.prompt_tokens(processor, tokenizer, "en")
    with pytest.raises(ValueError, match="unsupported language 'de'"):
        inference.prompt_tokens(processor, tokenizer, "de")


def test_log_mel_matches_a_direct_transform_of_one_tone(load_script):
    pytest.importorskip("scipy")
    inference = load_script("inference")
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

    features = inference.log_mel(audio, frontend)

    emphasized = np.pad(np.concatenate((audio[:1], audio[1:] - 0.97 * audio[:-1])), 256)
    window = np.pad(frontend["window"], 56)
    power = [np.abs(np.fft.rfft(emphasized[start : start + 512] * window)) ** 2 for start in range(0, 3200, 160)]
    expected = np.log(np.array(power) @ frontend["mel_filters"].T + 2.0**-24)
    expected = (expected - expected.mean(axis=0)) / (expected.std(axis=0, ddof=1) + 1e-5)
    assert features.shape == (20, 128) and features.dtype == np.float32
    np.testing.assert_allclose(features, expected, atol=1e-3, rtol=1e-3)


def test_log_mel_rejects_a_clip_too_short_to_normalize(load_script):
    pytest.importorskip("scipy")
    inference = load_script("inference")

    with pytest.raises(ValueError, match="at least 320 samples"):
        inference.log_mel(np.zeros(319, np.float32), {"n_fft": 512, "hop_length": 160})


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
    inference = load_script("inference")
    config = runtime_config(load_script)

    if error is None:
        assert inference.encoded_rows(config, values).shape == (1, 438, 8192)
    else:
        with pytest.raises(RuntimeError, match=error):
            inference.encoded_rows(config, values)


def test_accuracy_requires_the_runtime_config_even_when_resources_hold_licenses(load_script, tmp_path):
    accuracy = load_script("accuracy")
    mpk = tmp_path / "encoder_mpk.tar.gz"
    mpk.touch()
    (tmp_path / "resources/licenses").mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="runtime_config.json"):
        accuracy.main(
            [
                "--mpk",
                f"model={mpk}",
                "--resources",
                str(tmp_path / "resources"),
                "--dataset",
                "fleurs-en-us-test=path",
                "--output",
                "unused",
            ]
        )


def test_the_runtime_config_holds_a_35_second_clip_at_the_shared_sample_rate(load_script):
    config = runtime_config(load_script)

    assert config["mel_frames"] * config["hop_length"] == 35 * config["sample_rate"]
    assert math.prod(config["outputs"][0]["shape"]) == 438 * 8192
    # The rate of the recordings both stages read.
    assert fleurs.SAMPLE_RATE == librispeech.SAMPLE_RATE == config["sample_rate"]
