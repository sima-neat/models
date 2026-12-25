from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from model_registry.model import load_model
from model_registry.model_tests import measured_shortfalls


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_wer_stays_within_one_percentage_point_of_fp32(accuracy, model_dir):
    (baseline,) = (
        entry["metrics"]["wer"]
        for entry in load_model(model_dir)["reference_metrics"]
        if entry["origin"] == "baseline" and entry["dataset"] == {"id": "fleurs", "split": "test"}
    )

    measured = accuracy["datasets"]["fleurs-en-us-test"]["metrics"]["wer"]

    assert measured <= baseline + 0.01, f"BlueV3 WER {measured:.2%} exceeds FP32 {baseline:.2%} by more than 1 point"


def test_accuracy_scores_every_unique_prompt(accuracy):
    dataset = accuracy["datasets"]["fleurs-en-us-test"]
    assert dataset["evaluated_samples"] == dataset["available_samples"] == 350


def test_ctc_collapses_repeats_before_removing_blanks(load_script):
    ctc_text = load_script("utils.accuracy_helpers").ctc_text
    labels = {0: "<pad>", 1: "A", 2: "L", 3: "|"}
    logits = np.eye(4)[[1, 1, 2, 0, 2, 2, 3, 3, 1]]
    assert ctc_text(logits[None], labels) == "ALL A"
    logits[0, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ctc_text(logits[None], labels)


@pytest.mark.parametrize("first", ["bat", ""])
def test_repeated_recordings_count_once_and_wer_uses_the_corpus_word_count(
    load_script, monkeypatch, tmp_path, write_marked_fleurs, first
):
    accuracy = load_script("accuracy")
    write_marked_fleurs(tmp_path, {"a.wav": "cat", "b.wav": "walk to school", "c.wav": "cat"})
    transcripts = {"cat": first, "walk to school": "walk to school"}
    # The synthesized waveform stands for its text, so a swapped transcript would change the score.
    recognizer = SimpleNamespace(transcribe=lambda waveform, sample_rate: transcripts[waveform])
    monkeypatch.setattr(accuracy, "Recognizer", lambda runtime_dir: recognizer)
    tts = SimpleNamespace(runtime_dir=tmp_path, SAMPLE_RATE_HZ=44100, synthesize=lambda text: text)

    references, available = accuracy.load_dataset(tmp_path, None)
    scored = accuracy.evaluate(references, available, *accuracy.predict(tts, references))

    assert scored["available_samples"] == scored["evaluated_samples"] == 2
    assert scored["metrics"] == {"wer": 0.25}


@pytest.mark.parametrize("swapped_step", [None, 0, 7])
def test_guidance_checks_both_slots_at_every_step(load_script, tmp_path, swapped_step):
    accuracy = load_script("accuracy")
    cls = accuracy.BlueV3
    # Two valid frames. The slots are deliberately distinguishable.
    reference = np.empty((8, 2, 2, 144), np.float32)
    reference[:, 0] = 2
    reference[:, 1] = 1
    np.savez(tmp_path / "guidance.npz", ids=[1, 2], seed=13, velocities=reference)
    latents = []

    def velocities(prepared, latent, step):
        latents.append(latent)
        values = np.full((2, *cls.LATENT_SHAPE), 99, np.float32)
        values[:, 0, :2] = reference[step][::-1] if step == swapped_step else reference[step]
        return values

    tts = Mock(wraps=cls, runtime_dir=tmp_path, velocities=velocities)
    for name in ("DENOISING_STEPS", "GUIDANCE_BATCH", "LATENT_CHANNELS", "LATENT_SHAPE"):
        setattr(tts, name, getattr(cls, name))
    tts.prepare_sentence = Mock(return_value=SimpleNamespace(frames=2, noise=np.zeros(cls.LATENT_SHAPE, np.float32)))

    if swapped_step is None:
        accuracy.verify_guidance(tts)
        tts.prepare_sentence.assert_called_once_with([1, 2], 13)
        # Each step adds (4 * 2 - 3 * 1) / 8 to the valid frames only.
        np.testing.assert_array_equal([latent[0, 0, 0] for latent in latents], np.arange(8) * 5 / 8)
        assert not latents[-1][0, 2:].any()
    else:
        with pytest.raises(ValueError, match=f"step {swapped_step}"):
            accuracy.verify_guidance(tts)


def test_fp32_baseline_runs_each_guidance_slot_through_the_converted_graphs(load_script):
    baseline = load_script("baseline_accuracy")
    contract = load_script("vector_contract").COMPILED_INPUT_SHAPES
    rng = np.random.default_rng(0)
    # Channels last, with both guidance slots, as the class prepares them for the compiled estimator.
    inputs = [rng.random((2, height, width, channels), np.float32) for _, channels, height, width in contract.values()]
    calls = []

    def run(_, feeds):
        calls.append(feeds)
        return [feeds["noisy_latent"] * 2]

    tts = baseline.FP32BlueV3.__new__(baseline.FP32BlueV3)
    tts.vector_inputs = lambda prepared, latent, step: inputs
    tts.estimator = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name=name) for name in contract], run=run)
    tts.waveform_decoder = SimpleNamespace(
        run=lambda _, feeds: [np.arange(512 * 1152, dtype=np.float32).reshape(1, 1152, 1, 512).transpose(0, 3, 2, 1)]
    )

    velocities = tts.velocities(None, None, 0)

    assert [{name: value.shape for name, value in call.items()} for call in calls] == [contract, contract]
    np.testing.assert_array_equal(calls[1]["text_emb"][0, 5, 0], inputs[1][1, 0, :, 5])
    np.testing.assert_array_equal(velocities, inputs[0] * 2)
    # The vocoder returns consecutive blocks of 512 samples in its channels.
    np.testing.assert_array_equal(tts.vocode(np.zeros((1, 192, 144), np.float32)), np.arange(512 * 1152))
