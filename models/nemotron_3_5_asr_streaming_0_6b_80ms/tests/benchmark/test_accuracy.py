from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls
from model_report import speech_timing, speech_transcript


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_the_seeded_200_of_the_647_fleurs_recordings(accuracy: dict[str, Any]) -> None:
    fleurs = accuracy["datasets"]["fleurs-en-us-test"]
    # model.yaml caps the dataset's samples at 200.
    assert (fleurs["evaluated_samples"], fleurs["available_samples"]) == (200, 647)


def test_accuracy_scores_each_transcript_against_its_own_raw_transcription(
    tmp_path: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    write_marked_fleurs: Callable[[Path, dict[str, str]], None],
) -> None:
    accuracy = load_script("accuracy")
    sentences = {"1.wav": "The colour is grey.", "2.wav": "A dog ran home.", "3.wav": "Birds sing."}
    # The first transcript differs only in case, punctuation and spelling. The second lacks a word.
    heard = ["the color is gray", "A dog ran", "Birds sing."]
    write_marked_fleurs(tmp_path / "dataset", sentences)
    package = tmp_path / "package"
    (package / "model").mkdir(parents=True)
    (package / "model/runtime_config.json").write_text("{}", encoding="utf-8")
    mpk = package / "nemotron_3_5_asr_streaming_0_6b_80ms_w8a16_mpk.tar.gz"
    mpk.write_bytes(b"")
    opened = []

    class FakeInference:
        def __init__(self, model_package_dir: Path) -> None:
            opened.append(model_package_dir)

        def __enter__(self) -> FakeInference:
            return self

        def __exit__(self, *_: object) -> None:
            opened.append("closed")

        def transcribe(
            self, audio: np.ndarray, *, language: str, on_stage_end: Callable[[str], None] | None = None
        ) -> Any:
            """What the model heard in the recording this sound belongs to."""
            opened.append(language)
            for text in ("partial", heard[round(float(audio[0]) * 100) - 1]):
                if on_stage_end is not None:
                    on_stage_end("features")
                    on_stage_end("encoder")
                yield text

    monkeypatch.setattr(accuracy, "Nemotron_3_5_AsrStreaming_0_6b_80ms", FakeInference)
    # The header of the report names the Core that measured.
    pyneat = SimpleNamespace(__version__="0.6.2", build_info=lambda: {"version": "0.6.2"})
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    arguments = [
        "--mpk",
        f"model={mpk}",
        "--dataset",
        f"fleurs-en-us-test={tmp_path / 'dataset'}",
    ]

    assert accuracy.main([*arguments, "--output", str(tmp_path / "results")]) == 0

    # The build folder is already a package, so the model opens it in place. Every recording starts with the en-US
    # prompt on one model instance, and the report says so.
    assert opened == [package.resolve(), *["en-US"] * 3, "closed"]
    report = json.loads((tmp_path / "results/model-report.json").read_text(encoding="utf-8"))
    fleurs = report["datasets"]["fleurs-en-us-test"]
    assert (fleurs["evaluated_samples"], fleurs["available_samples"], fleurs["split"]) == (3, 3, "test")
    assert fleurs["details"]["language"] == "en-US"
    # One of ten reference words is missing. As written, "colour" and "grey" differ too.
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


def test_decoder_emits_tokens_of_a_frame_until_blank_or_the_frame_limit(
    load_script: Callable[[str], ModuleType],
) -> None:
    inference = load_script("inference")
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
            """Frame 0 gives token 5 then blank. Frame 1 never gives blank. Frame 2 gives blank at once."""
            frame, previous = int(inputs["encoder_frame"][0, 0, 0]), int(inputs["predictor_output"][0, 0])
            token = {0: 5 if previous == 9 else 9, 1: 7, 2: 9}[frame]
            return [np.eye(10, dtype=np.float32)[token]]

    decoder = inference._Decoder(Predictor(), Joiner(), config)
    decoder.step(np.arange(3, dtype=np.float32).reshape(1, 3, 1))

    assert decoder.tokens == [5, 7, 7, 7]
    # The predictor runs on the blank token first, then once after each token, on the states of the call before.
    assert predicted == [9, 5, 7, 7, 7]
    assert decoder.hidden[0, 0, 0] == 5 and decoder.cell[0, 0, 0] == 10


def test_bf16_bits_round_to_the_nearest_even_value(load_script: Callable[[str], ModuleType]) -> None:
    inference = load_script("inference")
    # BF16 keeps a float32's upper 16 bits. A halfway value rounds to the even one.
    exact, halfway_to_even, halfway_to_odd, above_half = 0x3F800000, 0x3F808000, 0x3F818000, 0x3F808001
    values = np.array([exact, halfway_to_even, halfway_to_odd, above_half], np.uint32).view(np.float32)

    assert inference.Nemotron_3_5_AsrStreaming_0_6b_80ms.bf16_bits(values).tolist() == [0x3F80, 0x3F80, 0x3F82, 0x3F81]
    assert inference.Nemotron_3_5_AsrStreaming_0_6b_80ms.bf16_bits(np.array([-2.0, 0.0], np.float32)).tolist() == [
        0xC000,
        0,
    ]


def _runtime_config(model_dir: Path, load_script: Callable[[str], ModuleType]) -> dict[str, Any]:
    """Build runtime_config.json as surgery.py writes it for the pinned checkpoint and chunk profile."""
    pytest.importorskip("onnx")
    surgery = load_script("surgery")
    document = json.loads((model_dir / "tests/fixtures/checkpoint_config.json").read_text(encoding="utf-8"))
    encoder = SimpleNamespace(**document["config"]["encoder_config"])
    config = SimpleNamespace(**{**document["config"], "encoder_config": encoder})
    processor_config = document["processor_config"]
    sizes = surgery.chunk_sizes(surgery.CHUNK_PROFILE, config, processor_config)
    return surgery.runtime_config(sizes, config, processor_config)


def test_baseline_runs_each_recording_from_zero_states_with_the_en_us_prompt(
    tmp_path: Path,
    model_dir: Path,
    load_script: Callable[[str], ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    write_marked_fleurs: Callable[[Path, dict[str, str]], None],
) -> None:
    pytest.importorskip("scipy")
    config = _runtime_config(model_dir, load_script)
    baseline = load_script("baseline_accuracy")
    write_marked_fleurs(tmp_path / "dataset", {"1.wav": "One.", "2.wav": "Two."})
    clocks = Mock(wraps=speech_transcript.StageClock)
    monkeypatch.setattr(speech_timing, "StageClock", clocks)
    calls = []
    # The FP32 encoder's ports: the chunk inputs, the language prompt, and one small tensor per cached state.
    input_shapes = {
        config["features_input"]: [1, config["mel_frames"], config["mel_bins"]],
        config["subsampling_mask"]["input"]: [1, config["subsampling_mask"]["rows"]],
        config["attention_bias"]["input"]: [1, config["chunk_frames"], config["attention_bias"]["width"]],
        config["language"]["input"]: [1, config["language"]["prompts"]],
        config["feature_state"]["input"]: [1, config["feature_state"]["width"]],
        **{name: [1, 4] for name in config["state_feedback"].values()},
    }
    output_names = [config["encoded_output"], *config["state_feedback"]]

    class Encoder:
        """Returns each state input plus one as the next state, so a test can tell zero states from later ones."""

        def get_inputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=name, shape=shape) for name, shape in input_shapes.items()]

        def get_outputs(self) -> list[SimpleNamespace]:
            return [SimpleNamespace(name=name) for name in output_names]

        def run(self, _: None, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            calls.append(feeds)
            encoded = np.zeros((1, config["chunk_frames"], 4), np.float32)
            return [encoded, *(feeds[name] + 1 for name in config["state_feedback"].values())]

    class Predictor:
        def run(self, _: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [np.zeros((1, 1, 4), np.float32), inputs["hidden"], inputs["cell"]]

    class Joiner:
        def run(self, _: None, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [np.eye(config["blank_token_id"] + 1, dtype=np.float32)[config["blank_token_id"]]]

    sessions = {"model.onnx": Encoder(), "predictor.onnx": Predictor(), "joiner.onnx": Joiner()}
    for session in sessions.values():
        session.get_providers = lambda: ["CPUExecutionProvider"]
    monkeypatch.setattr(baseline.onnx_baseline, "open_session", lambda graph: sessions[graph.name])
    # model.yaml's seeded 200-recording sample is larger than these two recordings, so both are scored.
    load_dataset = baseline.accuracy.load_dataset
    monkeypatch.setattr(baseline.accuracy, "load_dataset", lambda directory, limit: load_dataset(directory, None))
    filters = np.ones((config["mel_bins"], config["frontend"]["n_fft"] // 2 + 1), np.float32)
    window = np.hanning(config["frontend"]["win_length"]).astype(np.float32)
    tokenizer = SimpleNamespace(decode=lambda tokens, **_: "")
    prompts = {"auto": 101, "en-US": 3}
    assets = staticmethod(lambda directory: (config, prompts, filters, window, tokenizer))
    monkeypatch.setattr(baseline.FP32Transcriber, "_load_assets", assets)
    converted = tmp_path / "converted"
    converted.mkdir()
    for graph in sessions:
        (converted / graph).touch()
    output = tmp_path / "results"
    arguments = ["--model-dir", str(converted), "--dataset", f"fleurs-en-us-test={tmp_path / 'dataset'}"]

    assert baseline.main([*arguments, "--output", str(output)]) == 0

    report = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    assert report["datasets"]["fleurs-en-us-test"]["evaluated_samples"] == 2
    (reference,) = report["reference_metrics"]
    assert reference["dataset"] == {"id": "fleurs", "split": "test"}
    assert "en-US language prompt" in reference["conditions"]
    assert clocks.call_count == 2
    assert {int(call["language_one_hot"].argmax()) for call in calls} == {3}
    # Each one-second recording takes the same windows, and each starts from zero states.
    starts = [index for index, call in enumerate(calls) if not call["sub1"].any()]
    assert starts == [0, len(calls) // 2] and len(calls) % 2 == 0
    assert all(call[name].dtype == np.float32 for call in calls for name in call)
