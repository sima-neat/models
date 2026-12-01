from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

SAMPLE_RATE = 16000


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_fleurs_recording(accuracy: dict[str, Any]) -> None:
    fleurs = accuracy["datasets"]["fleurs-en-us-test"]
    assert fleurs["evaluated_samples"] == fleurs["available_samples"]


def _write_dataset(directory: Path, sentences: dict[str, str]) -> None:
    """A FLEURS test split with one second of sound per sentence, listed in reverse filename order."""
    wavfile = pytest.importorskip("scipy.io.wavfile")
    (directory / "audio/test").mkdir(parents=True)
    rows = []
    for position, (name, sentence) in enumerate(sentences.items(), start=1):
        audio = np.full(SAMPLE_RATE, position / 100, np.float32)
        wavfile.write(directory / "audio/test" / name, SAMPLE_RATE, audio)
        rows.append(f"{position}\t{name}\t{sentence}\t{sentence.lower()}\tx\t{len(audio)}\tFEMALE")
    (directory / "test.tsv").write_text("\n".join(reversed(rows)) + "\n", encoding="utf-8")


def test_accuracy_scores_each_transcript_against_its_own_raw_transcription(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("jiwer")
    accuracy = load_script("accuracy")
    sentences = {"1.wav": "The colour is grey.", "2.wav": "A dog ran home.", "3.wav": "Birds sing."}
    # The first transcript differs only in case, punctuation and spelling; the second lacks a word.
    heard = ["the color is gray", "A dog ran", "Birds sing."]
    _write_dataset(tmp_path / "dataset", sentences)
    package = tmp_path / "package"
    package.mkdir()
    (package / "runtime_config.json").write_text("{}", encoding="utf-8")
    (package / "encoder_mpk.tar.gz").write_bytes(b"")
    opened = []

    class Transcriber:
        def __init__(self, mpk: Path, resources: Path) -> None:
            opened.append((mpk, resources))

        def __enter__(self) -> Transcriber:
            return self

        def __exit__(self, *_: object) -> None:
            opened.append("closed")

        def transcribe(self, audio: np.ndarray, language: str) -> Any:
            """What the model heard in the recording this sound belongs to."""
            assert language == "en-US"
            yield "partial"
            yield heard[round(float(audio[0]) * 100) - 1]

    monkeypatch.setattr(accuracy, "Transcriber", Transcriber)
    # The header of the report names the Core that measured.
    pyneat = SimpleNamespace(__version__="0.6.2", build_info=lambda: {"version": "0.6.2"})
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    arguments = [
        "--mpk",
        f"model={package / 'encoder_mpk.tar.gz'}",
        "--dataset",
        f"fleurs-en-us-test={tmp_path / 'dataset'}",
    ]

    assert accuracy.main([*arguments, "--output", str(tmp_path / "results")]) == 0

    assert opened == [((package / "encoder_mpk.tar.gz").resolve(), package.resolve()), "closed"]
    report = json.loads((tmp_path / "results/model-report.json").read_text(encoding="utf-8"))
    fleurs = report["datasets"]["fleurs-en-us-test"]
    assert (fleurs["evaluated_samples"], fleurs["available_samples"], fleurs["split"]) == (3, 3, "test")
    assert fleurs["details"]["language"] == "en-US"
    # One of ten reference words is missing; as written, "colour" and "grey" differ too.
    assert fleurs["metrics"]["wer"] == pytest.approx(1 / 10)
    assert fleurs["metrics"]["wer_as_written"] == pytest.approx(3 / 10)
    # The missing word is 4 of the 34 characters the normalized references hold.
    assert fleurs["metrics"]["cer"] == pytest.approx(4 / 34)
    last_line = capsys.readouterr().out.splitlines()[-1]
    assert json.loads(last_line) == {name: round(value, 4) for name, value in fleurs["metrics"].items()}

    assert accuracy.main([*arguments, "--output", str(tmp_path / "sampled"), "--limit", "2"]) == 0
    sampled = json.loads((tmp_path / "sampled/model-report.json").read_text(encoding="utf-8"))
    assert sampled["datasets"]["fleurs-en-us-test"]["evaluated_samples"] == 2
    assert sampled["datasets"]["fleurs-en-us-test"]["available_samples"] == 3


def test_a_limit_selects_the_same_recordings_every_time(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    rows = [["", f"{index:03}.wav"] for index in range(100)]

    selected = accuracy.sample(rows, 10)

    assert selected == accuracy.sample(rows, 10) and len(selected) == 10
    assert selected == sorted(selected, key=lambda row: row[1]) and selected != rows[:10]
    assert accuracy.sample(rows, None) == rows


@pytest.mark.parametrize("values", [["encoder.tar.gz"], ["encoder=encoder.tar.gz"], ["model=a", "decoder=b"]])
def test_parse_mpks_accepts_only_the_declared_component(
    load_script: Callable[[str], ModuleType], values: list[str]
) -> None:
    accuracy = load_script("accuracy")

    assert accuracy.parse_mpks(["model=encoder.tar.gz"]) == Path("encoder.tar.gz")
    with pytest.raises(SystemExit, match="--mpk must name exactly model=<path>"):
        accuracy.parse_mpks(values)


@pytest.mark.parametrize(
    ("change", "message"),
    [("six columns", "7-column FLEURS"), ("a folder in a name", "without folders"), ("another length", "sample count")],
)
def test_accuracy_rejects_a_dataset_that_is_not_the_extracted_fleurs_split(
    tmp_path: Path, load_script: Callable[[str], ModuleType], change: str, message: str
) -> None:
    accuracy = load_script("accuracy")
    _write_dataset(tmp_path, {"1.wav": "The cat sat."})
    row = (tmp_path / "test.tsv").read_text(encoding="utf-8").strip().split("\t")
    if change == "six columns":
        row = row[:-1]
    elif change == "a folder in a name":
        row[1] = "audio/1.wav"
    else:
        row[5] = "15999"
    (tmp_path / "test.tsv").write_text("\t".join(row) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        rows = accuracy.recordings(tmp_path)
        accuracy.transcribe_recordings(SimpleNamespace(transcribe=lambda *_: iter(["text"])), tmp_path, rows)


def test_decoder_emits_tokens_of_a_frame_until_blank_or_the_frame_limit(
    load_script: Callable[[str], ModuleType],
) -> None:
    runtime = load_script("benchmark_runtime")
    config = {"blank_token_id": 9, "max_symbols_per_step": 3, "decoder_layers": 2, "decoder_hidden_size": 4}
    predicted = []

    class Predictor:
        def run(self, _: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            """The token as the prediction, and states that count the calls."""
            assert inputs["hidden"].shape == inputs["cell"].shape == (2, 1, 4)
            predicted.append(int(inputs["token"][0, 0]))
            return [inputs["token"].astype(np.float32), inputs["hidden"] + 1, inputs["cell"] + 2]

    class Joiner:
        def run(self, _: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            """Frame 0 gives token 5 then blank; frame 1 never gives blank; frame 2 gives blank at once."""
            frame, previous = int(inputs["encoder_frame"][0, 0, 0]), int(inputs["predictor_output"][0, 0])
            token = {0: 5 if previous == 9 else 9, 1: 7, 2: 9}[frame]
            return [np.eye(10, dtype=np.float32)[token]]

    decoder = runtime.Decoder(Predictor(), Joiner(), config)
    decoder.step(np.arange(3, dtype=np.float32).reshape(1, 3, 1))

    assert decoder.tokens == [5, 7, 7, 7]
    # The predictor runs on the blank token first, then once after each token, on the states of the call before.
    assert predicted == [9, 5, 7, 7, 7]
    assert decoder.hidden[0, 0, 0] == 5 and decoder.cell[0, 0, 0] == 10


def test_bf16_bits_round_to_the_nearest_even_value(load_script: Callable[[str], ModuleType]) -> None:
    runtime = load_script("benchmark_runtime")
    # BF16 keeps a float32's upper 16 bits; a value halfway between two of them goes to the even one.
    exact, halfway_to_even, halfway_to_odd, above_half = 0x3F800000, 0x3F808000, 0x3F818000, 0x3F808001
    values = np.array([exact, halfway_to_even, halfway_to_odd, above_half], np.uint32).view(np.float32)

    assert runtime.bf16_bits(values).tolist() == [0x3F80, 0x3F80, 0x3F82, 0x3F81]
    assert runtime.bf16_bits(np.array([-2.0, 0.0], np.float32)).tolist() == [0xC000, 0]


@pytest.mark.parametrize("layout", ["beside the MPK", "in resources", "in the model folder of resources", "missing"])
def test_runtime_directory_finds_the_runtime_files(
    tmp_path: Path, load_script: Callable[[str], ModuleType], layout: str
) -> None:
    runtime = load_script("benchmark_runtime")
    build, resources = tmp_path / "build", tmp_path / "resources"
    (resources / "model").mkdir(parents=True)
    build.mkdir()
    expected = {
        "beside the MPK": build,
        "in resources": resources,
        "in the model folder of resources": resources / "model",
    }.get(layout)
    if expected:
        (expected / "runtime_config.json").write_text("{}", encoding="utf-8")

    if expected:
        assert runtime.runtime_directory(build / "encoder_mpk.tar.gz", resources) == expected
    else:
        with pytest.raises(FileNotFoundError, match="runtime_config.json is in none of"):
            runtime.runtime_directory(build / "encoder_mpk.tar.gz", resources)
