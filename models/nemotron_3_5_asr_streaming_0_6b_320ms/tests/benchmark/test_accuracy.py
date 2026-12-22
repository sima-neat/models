from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from model_inputs.librispeech import SAMPLE_RATE
from model_registry.model_tests import measured_shortfalls
from model_report import speech_timing, speech_transcript


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


@pytest.mark.parametrize(
    ("name", "available"), [("fleurs-en-us-test", 647), ("librispeech-val", 2939), ("fleurs-ja-jp-test", 650)]
)
def test_accuracy_scores_the_declared_sample_of_each_dataset(
    accuracy: dict[str, Any], declared_sample_scored, name: str, available: int
) -> None:
    declared_sample_scored(accuracy, name, available=available)


def test_accuracy_scores_japanese_by_character_error_rate_alone_with_its_prompt(accuracy: dict[str, Any]) -> None:
    japanese = accuracy["datasets"]["fleurs-ja-jp-test"]
    assert set(japanese["metrics"]) == {"cer"}
    assert japanese["details"]["language"] == "ja-JP"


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
    # The first transcript differs only in case, punctuation and spelling. The second lacks a word. The Japanese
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
    (package / "model").mkdir(parents=True)
    (package / "model/runtime_config.json").write_text("{}", encoding="utf-8")
    mpk = package / "nemotron_3_5_asr_streaming_0_6b_320ms_w8a16_mpk.tar.gz"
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
            """What the model heard in the recording this sound belongs to. The Japanese one needs its prompt."""
            opened.append(language)
            position = round(float(audio[0]) * 100)
            if position == 1 and language == "ja-JP":
                position = len(heard)
            for text in ("partial", heard[position - 1]):
                if on_stage_end is not None:
                    on_stage_end("features")
                    on_stage_end("encoder")
                yield text

    monkeypatch.setattr(accuracy, "Nemotron_3_5_AsrStreaming_0_6b_320ms", FakeInference)
    # The header of the report names the Core that measured.
    pyneat = SimpleNamespace(__version__="0.6.2", build_info=lambda: {"version": "0.6.2"})
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    arguments = [
        "--mpk",
        f"model={mpk}",
        "--dataset",
        f"fleurs-en-us-test={tmp_path / 'dataset'}",
        "--dataset",
        f"librispeech-val={tmp_path / 'librispeech'}",
        "--dataset",
        f"fleurs-ja-jp-test={tmp_path / 'japanese'}",
    ]

    assert accuracy.main([*arguments, "--output", str(tmp_path / "results")]) == 0

    # The build folder is already a package, so the model opens it in place. Every English recording starts with the
    # en-US prompt and the Japanese one with ja-JP, on one model instance, and the report says so.
    assert opened == [package.resolve(), *["en-US"] * 5, "ja-JP", "closed"]
    report = json.loads((tmp_path / "results/model-report.json").read_text(encoding="utf-8"))
    fleurs = report["datasets"]["fleurs-en-us-test"]
    assert (fleurs["evaluated_samples"], fleurs["available_samples"], fleurs["split"]) == (3, 3, "test")
    assert fleurs["details"]["language"] == "en-US"
    # One of ten reference words is missing. As written, "colour" and "grey" differ too.
    assert fleurs["metrics"]["wer"] == pytest.approx(1 / 10)
    assert fleurs["metrics"]["wer_as_written"] == pytest.approx(3 / 10)
    # The missing word is 4 of the 34 characters the normalized references hold.
    assert fleurs["metrics"]["cer"] == pytest.approx(4 / 34)
    librispeech = report["datasets"]["librispeech-val"]
    assert (librispeech["evaluated_samples"], librispeech["available_samples"]) == (2, 2)
    assert (librispeech["split"], librispeech["details"]["language"]) == ("test-other", "en-US")
    # The normalization expands the contraction, so the words match as spoken and differ only as written.
    assert librispeech["metrics"]["wer"] == 0 and librispeech["metrics"]["wer_as_written"] > 0
    last_line = capsys.readouterr().out.splitlines()[-1]
    rounded = {name: round(value, 4) for name, value in fleurs["metrics"].items()}
    assert json.loads(last_line)["fleurs-en-us-test"] == rounded
    # Japanese is scored by character error rate alone: one character added to ten.
    japanese = report["datasets"]["fleurs-ja-jp-test"]
    assert (japanese["evaluated_samples"], japanese["details"]["language"]) == (1, "ja-JP")
    assert japanese["metrics"] == {"cer": pytest.approx(1 / 10)}

    # The cap applies to each dataset, and one with fewer recordings is scored whole.
    assert accuracy.main([*arguments, "--output", str(tmp_path / "sampled"), "--limit", "2"]) == 0
    sampled = json.loads((tmp_path / "sampled/model-report.json").read_text(encoding="utf-8"))
    assert sampled["datasets"]["fleurs-en-us-test"]["evaluated_samples"] == 2
    assert sampled["datasets"]["fleurs-en-us-test"]["available_samples"] == 3
    assert sampled["datasets"]["librispeech-val"]["evaluated_samples"] == 2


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

    assert inference.Nemotron_3_5_AsrStreaming_0_6b_320ms.bf16_bits(values).tolist() == [0x3F80, 0x3F80, 0x3F82, 0x3F81]
    assert inference.Nemotron_3_5_AsrStreaming_0_6b_320ms.bf16_bits(np.array([-2.0, 0.0], np.float32)).tolist() == [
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


def test_baseline_runs_each_recording_from_zero_states_with_its_dataset_prompt_and_scoring(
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
    write_marked_fleurs(tmp_path / "japanese", {"1.wav": "一。"})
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
    monkeypatch.setattr(baseline.onnx_baseline, "graph_sources", lambda graphs: sorted(path.name for path in graphs))
    written = {}
    monkeypatch.setattr(
        baseline.onnx_baseline,
        "write_results",
        lambda output, report: written.update(output=output, report=report),
        raising=False,
    )
    filters = np.ones((config["mel_bins"], config["frontend"]["n_fft"] // 2 + 1), np.float32)
    window = np.hanning(config["frontend"]["win_length"]).astype(np.float32)
    tokenizer = SimpleNamespace(decode=lambda tokens, **_: "")
    prompts = {"auto": 101, "en-US": 3, "ja-JP": 51}
    assets = staticmethod(lambda directory: (config, prompts, filters, window, tokenizer))
    monkeypatch.setattr(baseline.FP32Transcriber, "_load_assets", assets)
    converted = tmp_path / "converted"
    converted.mkdir()
    output = tmp_path / "results"
    arguments = [
        "--model-dir",
        str(converted),
        "--dataset",
        f"fleurs-en-us-test={tmp_path / 'dataset'}",
        "--dataset",
        f"fleurs-ja-jp-test={tmp_path / 'japanese'}",
    ]

    assert baseline.main([*arguments, "--output", str(output)]) == 0

    report = written["report"]
    assert written["output"] == output
    assert report["model"] == model_dir.name
    assert report["graphs"] == ["joiner.onnx", "model.onnx", "predictor.onnx"]
    dataset = report["datasets"]["fleurs-en-us-test"]
    assert list(report["datasets"]) == ["fleurs-en-us-test", "fleurs-ja-jp-test"]
    assert dataset["evaluated_samples"] == dataset["available_samples"] == 2
    assert dataset["sample_ids_sha256"] == hashlib.sha256(json.dumps(["1.wav", "2.wav"]).encode()).hexdigest()
    reference, japanese = report["reference_metrics"]
    assert reference["origin"] == "baseline" and reference["script"] == "scripts/baseline_accuracy.py"
    assert reference["dataset"] == {"id": "fleurs", "split": "test"}
    assert "320 ms cached chunks, en-US language prompt" in reference["conditions"]
    assert set(reference["metrics"]) == {"wer", "wer_as_written", "cer"}
    assert reference["conditions"].endswith("wer and cer after Whisper's English text normalization")
    # Japanese runs with ja-JP and is scored by cer alone after its own normalization.
    assert japanese["dataset"] == {"id": "fleurs-ja-jp", "split": "test"}
    assert "320 ms cached chunks, ja-JP language prompt" in japanese["conditions"]
    assert set(japanese["metrics"]) == {"cer"}
    assert "Japanese normalization" in japanese["conditions"] and "English" not in japanese["conditions"]
    # Aggregates only: no transcripts or references reach the report.
    assert "transcript" not in json.dumps(report)
    assert clocks.call_count == 3
    # Each one-second recording takes the same windows, and each starts from zero states.
    starts = [index for index, call in enumerate(calls) if not call["sub1"].any()]
    per_recording = len(calls) // 3
    assert starts == [0, per_recording, 2 * per_recording] and len(calls) % 3 == 0
    # The English recordings run with the en-US prompt and the Japanese one with ja-JP.
    prompts_used = [int(call["language_one_hot"].argmax()) for call in calls]
    assert prompts_used == [3] * 2 * per_recording + [51] * per_recording
    assert all(call[name].dtype == np.float32 for call in calls for name in call)
