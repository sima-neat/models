from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from model_registry.model import load_model
from model_registry.model_tests import measured_shortfalls


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_wer_stays_within_one_percentage_point_of_fp32(accuracy, model_dir):
    references = load_model(model_dir)["reference_metrics"]
    baseline, = (
        entry["metrics"]["wer"] for entry in references
        if entry.get("origin") == "fp32_baseline" and entry["dataset"] == {"id": "fleurs", "split": "en-us-test"}
    )

    measured = accuracy["datasets"]["fleurs-en-us-test"]["metrics"]["wer"]

    assert measured <= baseline + 0.01, f"BlueV3 WER {measured:.2%} exceeds FP32 {baseline:.2%} by more than 1 point"


def test_accuracy_scores_the_declared_unique_prompts(accuracy, declared_sample_scored):
    declared_sample_scored(accuracy, "fleurs-en-us-test", available=350)


def test_timed_and_scored_synthesis_match(model_dir, load_script):
    def synthesis(name):
        source = (model_dir / "scripts" / f"{name}.py").read_text(encoding="utf-8")
        return source.split("# Shared synthesis\n", 1)[1].split("# End shared synthesis\n", 1)[0]

    assert synthesis("accuracy") == synthesis("performance")
    assert inspect.getsource(load_script("accuracy").english_chunks) == inspect.getsource(
        load_script("performance").english_chunks
    )


def test_ctc_collapses_repeats_before_removing_blanks(load_script):
    accuracy = load_script("accuracy")
    labels = {0: "<pad>", 1: "A", 2: "L", 3: "|"}
    logits = np.eye(4)[[1, 1, 2, 0, 2, 2, 3, 3, 1]]
    assert accuracy.decode(logits[None], labels) == "ALL A"
    logits[0, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        accuracy.decode(logits[None], labels)


def test_synthesis_applies_one_gain_across_all_chunks_and_keeps_the_gap(load_script):
    accuracy = load_script("accuracy")
    calls = []

    def raw(ids, seed):
        calls.append((ids, seed))
        return np.array(ids, dtype=np.float32)

    result = accuracy.synthesize(raw, [[2], [1]])
    assert calls == [([2], 11), ([1], 12)]
    assert result.shape == (4412,)
    assert not result[1:-1].any()
    np.testing.assert_allclose(result[[0, -1]], [0.95, 0.475])


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf])
def test_synthesis_rejects_a_broken_chunk_inside_an_audible_prompt(load_script, bad):
    accuracy = load_script("accuracy")
    with pytest.raises(ValueError, match="chunk 2"):
        accuracy.synthesize(lambda ids, seed: np.array(ids), [[1.0], [bad]])


@pytest.mark.parametrize("first", ["bat", ""])
def test_repeated_recordings_count_once_and_wer_uses_the_corpus_word_count(
    load_script, monkeypatch, tmp_path, write_marked_fleurs, first
):
    accuracy = load_script("accuracy")
    write_marked_fleurs(tmp_path, {"a.wav": "cat", "b.wav": "walk to school", "c.wav": "cat"})
    hypotheses = iter([first, "walk to school"])

    class Recognizer:
        def transcribe(self, audio):
            return next(hypotheses)

    monkeypatch.setattr(accuracy, "Recognizer", lambda assets: Recognizer())
    monkeypatch.setattr(accuracy, "english_chunks", lambda text, assets: [[1]])

    scored = accuracy.score(lambda ids, seed: np.ones(10, np.float32), tmp_path, tmp_path, None)

    assert scored["available_samples"] == scored["evaluated_samples"] == 2
    assert scored["metrics"] == {"wer": 0.25}


def test_fp32_uses_the_shipped_guided_step_eight_times(load_script):
    from unittest.mock import Mock

    baseline = load_script("fp32_baseline_accuracy")
    pipeline = baseline.FloatPipeline.__new__(baseline.FloatPipeline)
    pipeline.speed = 1.0
    pipeline.style_dp = np.zeros((1, 8, 16), np.float32)
    pipeline.style = np.zeros((1, 50, 256), np.float32)
    pipeline.duration = Mock()
    pipeline.duration.run.return_value = [np.array([0.1], np.float32)]
    pipeline.encoder = Mock()
    embedding = np.full((1, 256, 3), 5, np.float32)
    pipeline.encoder.run.return_value = [embedding]
    steps = []

    def advance(_, inputs):
        assert inputs["text_emb"] is embedding
        assert inputs["latent_mask"].shape == (1, 1, 2)
        assert inputs["text_mask"].shape == (1, 1, 3)
        steps.append((inputs["current_step"].item(), inputs["total_step"].item(), inputs["cfg_scale"].item()))
        return [inputs["noisy_latent"] + 1]

    pipeline.vector = Mock()
    pipeline.vector.run.side_effect = advance
    pipeline.vocoder = Mock()
    pipeline.vocoder.run.return_value = [np.ones((1, 6144), np.float32)]

    wave = pipeline.raw([4, 5, 6], seed=11)

    assert steps == [(i, 8, 4) for i in range(8)]
    assert wave.shape == (6144,)
    latent = pipeline.vocoder.run.call_args.args[1]["latent"]
    expected = np.random.RandomState(11).randn(1, 144, 2).astype(np.float32) + 8
    np.testing.assert_allclose(latent, expected, atol=1e-6)


@pytest.mark.parametrize("swapped_step", [None, 0, 7])
def test_guidance_checks_both_slots_at_every_step(load_script, tmp_path, monkeypatch, swapped_step):
    from unittest.mock import Mock

    accuracy = load_script("accuracy")
    # Two valid frames and a padded one. The slots are deliberately distinguishable.
    reference = np.empty((8, 2, 2, 144), np.float32)
    reference[:, 0] = 2
    reference[:, 1] = 1
    np.savez(tmp_path / "guidance.npz", ids=[1, 2], seed=13, velocities=reference)
    sentence = accuracy.Sentence(2, np.zeros((1, 3, 144), np.float32), np.array([[[1], [1], [0]]]),
                                 None, None, None)
    pipeline = Mock()
    pipeline.prepare.return_value = sentence

    def run(inputs, timeout_ms):
        values = reference[sentence.step]
        if sentence.step == swapped_step:
            values = values[::-1]
        return np.pad(values, ((0, 0), (0, 1), (0, 0)), constant_values=99)

    pipeline.vector.run.side_effect = run
    monkeypatch.setattr(accuracy, "output_array", lambda result: result)
    if swapped_step is None:
        accuracy.verify_guidance(pipeline, tmp_path)
        pipeline.prepare.assert_called_once_with([1, 2], 13)
        assert sentence.step == 8
        np.testing.assert_array_equal(sentence.latent[0, :2], 5)
        assert not sentence.latent[0, 2].any()
    else:
        with pytest.raises(ValueError, match=f"step {swapped_step + 1}"):
            accuracy.verify_guidance(pipeline, tmp_path)


def test_guidance_requires_the_compiled_package_reference(load_script, tmp_path):
    with pytest.raises(SystemExit, match="guidance.npz.*ZIP"):
        load_script("accuracy").verify_guidance(None, tmp_path)
