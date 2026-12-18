from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_inputs.librispeech import SAMPLE_RATE
from model_registry.model_tests import measured_shortfalls
from model_report.speech_transcript import STAGES, Step


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_fleurs_recording(accuracy: dict[str, Any]) -> None:
    fleurs = accuracy["datasets"]["fleurs-en-us-test"]
    assert fleurs["evaluated_samples"] == fleurs["available_samples"]


def test_accuracy_scores_the_seeded_200_of_the_650_japanese_recordings_by_character_error_rate_alone(
    accuracy: dict[str, Any],
) -> None:
    japanese = accuracy["datasets"]["fleurs-ja-jp-test"]
    # accuracy.py's DATASET_SAMPLES caps FLEURS Japanese at 200.
    assert (japanese["evaluated_samples"], japanese["available_samples"]) == (200, 650)
    assert set(japanese["metrics"]) == {"cer"}
    assert japanese["details"]["language"] == "ja-JP"


def test_accuracy_scores_the_declared_sample_of_librispeech(accuracy: dict[str, Any], declared_sample_scored) -> None:
    declared_sample_scored(accuracy, "librispeech-val", available=2939)


def test_accuracy_scores_each_transcript_against_its_own_raw_transcription(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    write_librispeech: Callable[[Path, dict[str, tuple[str, Any]]], None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    write_marked_fleurs: Callable[[Path, dict[str, str]], None],
) -> None:
    accuracy = load_script("accuracy")
    sentences = {"1.wav": "The colour is grey.", "2.wav": "A dog ran home.", "3.wav": "Birds sing."}
    # The first transcript differs only in case, punctuation and spelling; the second lacks a word. The Japanese
    # recording, numbered on from LibriSpeech's, is heard with one character added to its ten.
    heard = ["the color is gray", "A dog ran", "Birds sing.", "they are here", "no", "今日は良い天気でしたね。"]
    write_marked_fleurs(tmp_path / "dataset", sentences)
    write_marked_fleurs(tmp_path / "japanese", {"1.wav": "今日は良い天気でした。"})
    # LibriSpeech's references are upper case without punctuation. Each recording's samples hold its position in
    # `heard`, numbered on from FLEURS's, as hundredths of full scale.
    write_librispeech(
        tmp_path / "librispeech",
        {
            "1-2-0000.wav": ("THEY'RE HERE", np.full(SAMPLE_RATE, round(4 / 100 * 32768), "<i2")),
            "1-2-0001.wav": ("NO", np.full(SAMPLE_RATE, round(5 / 100 * 32768), "<i2")),
        },
    )
    package = tmp_path / "package"
    package.mkdir()
    (package / "runtime_config.json").write_text("{}", encoding="utf-8")
    (package / "encoder_mpk.tar.gz").write_bytes(b"")
    opened = []
    prompts = {"en-US": 10, "ja-JP": 51}

    class Transcriber:
        def __init__(self, mpk: Path, resources: Path, language: str) -> None:
            opened.append((mpk, resources, language))
            self.language_prompt = prompts[language]

        def prompt_index(self, language: str) -> int:
            return prompts[language]

        def __enter__(self) -> Transcriber:
            return self

        def __exit__(self, *_: object) -> None:
            opened.append("closed")

        def transcribe(self, audio: np.ndarray) -> Any:
            """What the model heard in the recording this sound belongs to; the Japanese one only with its prompt."""
            position = round(float(audio[0]) * 100)
            if position == 1 and self.language_prompt == prompts["ja-JP"]:
                position = len(heard)
            for text in ("partial", heard[position - 1]):
                yield Step(text, dict.fromkeys(STAGES, 0.0), 0.0)

    monkeypatch.setattr(accuracy, "Transcriber", Transcriber)
    # The header of the report names the Core that measured.
    pyneat = SimpleNamespace(__version__="0.6.2", build_info=lambda: {"version": "0.6.2"})
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    arguments = [
        "--mpk",
        f"model={package / 'encoder_mpk.tar.gz'}",
        "--dataset",
        f"fleurs-en-us-test={tmp_path / 'dataset'}",
        "--dataset",
        f"librispeech-val={tmp_path / 'librispeech'}",
        "--dataset",
        f"fleurs-ja-jp-test={tmp_path / 'japanese'}",
    ]

    assert accuracy.main([*arguments, "--output", str(tmp_path / "results")]) == 0

    # The model opens with the en-US prompt, and the report says which prompt each dataset ran with.
    assert opened == [((package / "encoder_mpk.tar.gz").resolve(), package.resolve(), "en-US"), "closed"]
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
    librispeech = report["datasets"]["librispeech-val"]
    assert (librispeech["evaluated_samples"], librispeech["available_samples"]) == (2, 2)
    assert (librispeech["split"], librispeech["details"]["language"]) == ("test-other", "en-US")
    # The normalization expands the contraction, so the words match as spoken and differ only as written.
    assert librispeech["metrics"]["wer"] == 0 and librispeech["metrics"]["wer_as_written"] > 0
    rounded = {name: round(value, 4) for name, value in fleurs["metrics"].items()}
    assert json.loads(last_line)["fleurs-en-us-test"] == rounded
    # Japanese runs with its own prompt and is scored by character error rate alone: one character added to ten.
    japanese = report["datasets"]["fleurs-ja-jp-test"]
    assert (japanese["evaluated_samples"], japanese["details"]["language"]) == (1, "ja-JP")
    assert japanese["metrics"] == {"cer": pytest.approx(1 / 10)}

    # The cap applies to each dataset, and one with fewer recordings is scored whole.
    assert accuracy.main([*arguments, "--output", str(tmp_path / "sampled"), "--limit", "2"]) == 0
    sampled = json.loads((tmp_path / "sampled/model-report.json").read_text(encoding="utf-8"))
    assert sampled["datasets"]["fleurs-en-us-test"]["evaluated_samples"] == 2
    assert sampled["datasets"]["fleurs-en-us-test"]["available_samples"] == 3
    # A cap below 1 is refused before the model loads.
    with pytest.raises(SystemExit):
        accuracy.main([*arguments, "--limit", "0"])
    assert sampled["datasets"]["librispeech-val"]["evaluated_samples"] == 2
    # A dataset with a cap of its own is scored on that many, below --limit.
    monkeypatch.setitem(accuracy.DATASET_SAMPLES, "fleurs-en-us-test", 1)
    assert accuracy.main([*arguments, "--output", str(tmp_path / "capped"), "--limit", "2"]) == 0
    capped = json.loads((tmp_path / "capped/model-report.json").read_text(encoding="utf-8"))
    assert capped["datasets"]["fleurs-en-us-test"]["evaluated_samples"] == 1
    assert capped["datasets"]["librispeech-val"]["evaluated_samples"] == 2


@pytest.mark.parametrize("values", [["encoder.tar.gz"], ["encoder=encoder.tar.gz"], ["model=a", "decoder=b"]])
def test_parse_mpks_accepts_only_the_declared_component(
    load_script: Callable[[str], ModuleType], values: list[str]
) -> None:
    accuracy = load_script("accuracy")

    assert accuracy.parse_mpks(["model=encoder.tar.gz"]) == Path("encoder.tar.gz")
    with pytest.raises(SystemExit, match="--mpk must name exactly model=<path>"):
        accuracy.parse_mpks(values)


def test_decoder_emits_tokens_of_a_frame_until_blank_or_the_frame_limit(
    load_script: Callable[[str], ModuleType],
) -> None:
    accuracy = load_script("accuracy")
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

    decoder = accuracy.Decoder(Predictor(), Joiner(), config)
    decoder.step(np.arange(3, dtype=np.float32).reshape(1, 3, 1))

    assert decoder.tokens == [5, 7, 7, 7]
    # The predictor runs on the blank token first, then once after each token, on the states of the call before.
    assert predicted == [9, 5, 7, 7, 7]
    assert decoder.hidden[0, 0, 0] == 5 and decoder.cell[0, 0, 0] == 10


def test_bf16_bits_round_to_the_nearest_even_value(load_script: Callable[[str], ModuleType]) -> None:
    accuracy = load_script("accuracy")
    # BF16 keeps a float32's upper 16 bits; a value halfway between two of them goes to the even one.
    exact, halfway_to_even, halfway_to_odd, above_half = 0x3F800000, 0x3F808000, 0x3F818000, 0x3F808001
    values = np.array([exact, halfway_to_even, halfway_to_odd, above_half], np.uint32).view(np.float32)

    assert accuracy.bf16_bits(values).tolist() == [0x3F80, 0x3F80, 0x3F82, 0x3F81]
    assert accuracy.bf16_bits(np.array([-2.0, 0.0], np.float32)).tolist() == [0xC000, 0]


@pytest.mark.parametrize("layout", ["beside the MPK", "in resources", "in the model folder of resources", "missing"])
def test_runtime_directory_finds_the_runtime_files(
    tmp_path: Path, load_script: Callable[[str], ModuleType], layout: str
) -> None:
    accuracy = load_script("accuracy")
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
        assert accuracy.runtime_directory(build / "encoder_mpk.tar.gz", resources) == expected
    else:
        with pytest.raises(FileNotFoundError, match="runtime_config.json is in none of"):
            accuracy.runtime_directory(build / "encoder_mpk.tar.gz", resources)
