"""accuracy.py's scoring, the code that runs the model, and the published accuracy report."""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls
from model_report.speech_transcript import STAGES, Step


def test_fp32_baseline_uses_shared_fleurs_and_scorer(load_script, monkeypatch, write_silent_fleurs, tmp_path):
    accuracy = load_script("accuracy")
    monkeypatch.setitem(sys.modules, "accuracy", accuracy)

    class Options:
        def add_session_config_entry(self, *_):
            pass

    class Session:
        def __init__(self, *_args, **_kwargs):
            pass

        def get_inputs(self):
            return [SimpleNamespace(shape=[1, 80000])]

        def run(self, _outputs, inputs):
            assert inputs["input_values"].shape == (1, 80000)
            return [np.zeros((1, 249, 32), dtype=np.float32)]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(SessionOptions=Options, InferenceSession=Session))
    baseline = load_script("fp32_baseline_accuracy")
    write_silent_fleurs(tmp_path / "dataset", {"a.wav": 1})
    output = tmp_path / "fp32.json"
    arguments = ["--onnx", "model.onnx", "--dataset", f"fleurs-en-us-test={tmp_path / 'dataset'}"]
    arguments += ["--output", str(output)]
    assert baseline.main(arguments) == 0
    report = json.loads(output.read_text())
    assert report["evaluated_samples"] == 1
    assert report["metrics"] == {"wer": 1.0, "wer_as_written": 1.0, "cer": 1.0}


# The window frontend.onnx fixes, the frames the encoder gives for it, and the tokens of vocab.json.
WINDOW_SAMPLES, FRAMES, TOKENS = 80000, 249, 32
VOCAB = {"<pad>": 0, "|": 4, "A": 5, "B": 6}


def transcriber_with_encoder_tokens(accuracy, windows: list[dict[int, int]]):
    """A Transcriber whose encoder gives, for each window in turn, the token of each listed frame and the blank
    in every other frame. Returns it with the sample counts the frontend saw before padding."""
    heard = []

    def frontend_run(_, inputs):
        window = inputs["input_values"]
        assert window.shape == (1, WINDOW_SAMPLES)
        heard.append(window)
        return [np.zeros((1, FRAMES, 768), np.float32)]

    def encode(features):
        logits = np.full((FRAMES, TOKENS), -1.0, np.float32)
        tokens = np.zeros(FRAMES, np.int64)
        for frame, token in windows.pop(0).items():
            tokens[frame] = token
        logits[np.arange(FRAMES), tokens] = 1.0
        return logits

    transcriber = accuracy.Transcriber.__new__(accuracy.Transcriber)
    transcriber.vocab = VOCAB
    transcriber.window_samples = WINDOW_SAMPLES
    transcriber.frontend = SimpleNamespace(run=frontend_run)
    transcriber.encode = encode
    return transcriber, heard


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_fleurs_recording(accuracy: dict[str, Any]) -> None:
    fleurs = accuracy["datasets"]["fleurs-en-us-test"]
    assert fleurs["evaluated_samples"] == fleurs["available_samples"]


def test_accuracy_scores_each_recording_with_the_shared_scorer(load_script, tmp_path, monkeypatch, capsys):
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
    # a.wav comes first: the recordings run in filename order. The model writes capital letters.
    heard = iter(["GOOD MORNING", "HELLO THERE WORLD"])

    class Transcriber:
        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def transcribe(self, audio):
            assert len(audio) == 1600
            yield Step(next(heard), dict.fromkeys(STAGES, 0.0))

    reported = {}

    def from_accuracy(datasets):
        # The report writer reads PyNeat's version, which a host lacks, so the test takes what the script hands it.
        reported.update(datasets)
        return SimpleNamespace(save=lambda _: None, document={"datasets": datasets})

    monkeypatch.setattr(accuracy, "Transcriber", Transcriber)
    monkeypatch.setattr(accuracy.model_report, "from_accuracy", from_accuracy)
    mpk = tmp_path / "encoder_mpk.tar.gz"
    mpk.write_bytes(b"encoder")
    for name in ("frontend.onnx", "vocab.json"):
        (tmp_path / name).write_text("{}")
    arguments = ["--mpk", f"model={mpk}", "--dataset", f"fleurs-en-us-test={tmp_path}", "--output", str(tmp_path)]

    status = accuracy.main(arguments)

    result = reported["fleurs-en-us-test"]
    # One inserted word over four reference words, after both texts lose case and punctuation.
    assert result["metrics"]["wer"] == pytest.approx(0.25)
    assert set(result["metrics"]) == {"wer", "wer_as_written", "cer"}
    assert (result["split"], result["evaluated_samples"], result["available_samples"]) == ("test", 2, 2)
    assert result["details"]["inference_seconds"] >= 0
    assert status == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["wer"] == 0.25

    heard = iter(["GOOD MORNING"])
    assert accuracy.main([*arguments, "--limit", "1"]) == 0
    sampled = reported["fleurs-en-us-test"]
    assert (sampled["evaluated_samples"], sampled["available_samples"]) == (1, 2)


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


def test_neighboring_windows_give_consecutive_frames_and_count_a_token_across_them_once(load_script):
    accuracy = load_script("accuracy")
    # 6 s: a first window of 5 s and a last one that starts 4 s in. Frame 225 of the first window is frame 25 of
    # the second, so the first window stops before it and the second starts with it.
    windows = [{224: 5, 225: 6}, {24: 6, 25: 5, 27: 5}]
    transcriber, heard = transcriber_with_encoder_tokens(accuracy, windows)

    steps = list(transcriber.transcribe(np.ones(96000, np.float32)))

    # The A that ends the first window continues into the second, and a blank frame separates the next A.
    assert [step.text for step in steps] == ["A", "AA"]
    assert [set(step.stage_seconds) for step in steps] == [set(STAGES)] * 2
    assert len(heard) == 2 and not windows


def test_the_last_window_decodes_only_the_frames_that_hold_audio(load_script):
    accuracy = load_script("accuracy")
    # 70,000 samples fill 218 frames, so frame 218 is padding.
    transcriber, heard = transcriber_with_encoder_tokens(accuracy, [{217: 5, 218: 6}])
    audio = np.linspace(-1, 1, 70000, dtype=np.float32)

    texts = [step.text for step in transcriber.transcribe(audio)]

    assert texts == ["A"]
    # The window is normalized after its zero padding.
    (window,) = heard
    assert window.mean() == pytest.approx(0, abs=1e-4) and window.var() == pytest.approx(1, abs=1e-3)


def test_a_word_delimiter_becomes_a_space(load_script):
    accuracy = load_script("accuracy")
    decoder = accuracy.CtcDecoder(VOCAB)
    logits = np.full((5, TOKENS), -1.0, np.float32)
    logits[np.arange(5), [5, 4, 4, 6, 4]] = 1.0

    decoder.step(logits)

    assert decoder.text() == "A B"


def test_encode_requires_one_score_per_frame_and_token(load_script):
    accuracy = load_script("accuracy")
    transcriber = accuracy.Transcriber.__new__(accuracy.Transcriber)
    transcriber.vocab = VOCAB
    transcriber.pyneat = SimpleNamespace(
        Tensor=SimpleNamespace(from_numpy=lambda value, **_: value), TensorLayout=SimpleNamespace(HWC="HWC")
    )
    returned = [
        np.zeros((1, FRAMES, len(VOCAB)), np.float32),
        np.zeros((1, FRAMES - 1, len(VOCAB)), np.float32),
        np.full((1, FRAMES, len(VOCAB)), np.nan, np.float32),
    ]
    transcriber.runner = SimpleNamespace(
        run=lambda tensors, timeout_ms: [SimpleNamespace(to_numpy=lambda copy: returned.pop(0))]
    )
    features = np.zeros((1, FRAMES, 768), np.float32)

    assert transcriber.encode(features).shape == (FRAMES, len(VOCAB))
    with pytest.raises(RuntimeError, match="does not hold the expected"):
        transcriber.encode(features)
    with pytest.raises(RuntimeError, match="nonfinite"):
        transcriber.encode(features)


def test_runtime_files_are_found_beside_the_encoder_or_under_resources(load_script, tmp_path):
    accuracy = load_script("accuracy")
    compiled = tmp_path / "compiled/model"
    compiled.mkdir(parents=True)
    for name in ("frontend.onnx", "vocab.json"):
        (compiled / name).write_text("{}")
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
    (compiled / "vocab.json").unlink()
    with pytest.raises(FileNotFoundError, match="frontend.onnx and vocab.json"):
        accuracy.runtime_directory(mpk, tmp_path / "resources")
