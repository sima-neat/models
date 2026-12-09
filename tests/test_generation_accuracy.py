"""Accuracy of the models MoLE measures: the same seeded questions for every model, and reports LLiMa publishes."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pytest
from model_registry.benchmark_declarations import benchmark_runner
from model_registry.model import load_models
from model_report import from_accuracy
from model_report import generation_accuracy as accuracy
from model_report.generation_benchmark import DATASET_ARCHIVES

from tests.test_report_publication import publish, registered_build

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = {"llima": "0.7.0+test", "mole": "0.6.0+test", "build": {}}


def generation_models() -> list[dict]:
    return [model for model in load_models(ROOT) if "accuracy" in model and benchmark_runner(model) == "mole"]


def test_every_model_scores_the_same_questions_of_each_dataset():
    """One archive and one sample count per dataset, so the seeded subset is the same for every model."""
    declared = defaultdict(set)
    for model in generation_models():
        samples = model["accuracy"].get("samples")
        for name, dataset in model["accuracy"]["datasets"].items():
            declared[name].add((dataset["sha256"], dataset["size_bytes"], samples))
    assert set(declared) <= set(accuracy.SCORERS)
    assert all(len(pins) == 1 for pins in declared.values()), dict(declared)


def test_accuracy_scores_the_archive_performance_measures():
    """A model's accuracy and its performance dataset workloads read the same Dataset Registry archive."""
    for model in generation_models():
        for dataset in model["accuracy"]["datasets"].values():
            _, sha256, size = DATASET_ARCHIVES[dataset["id"]]
            assert (dataset["sha256"], dataset["size_bytes"]) == (sha256, size), model["id"]


def test_the_subset_is_seeded_and_a_full_limit_keeps_the_upstream_order():
    chosen = accuracy._sample(1319, 200)
    assert chosen == accuracy._sample(1319, 200)
    assert len(set(chosen)) == 200 and max(chosen) < 1319
    assert accuracy._sample(765, None) == accuracy._sample(765, 765) == list(range(765))


def test_a_dataset_without_a_scorer_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr("sys.argv", ["accuracy.py", "--deployment", str(tmp_path), "--dataset",
                                     f"coco-2017-val={tmp_path}", "--output", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        accuracy.main()


def mole_report() -> dict:
    return from_accuracy({"gsm8k-val": {
        "metrics": {"gsm8k_exact_match": 0.5}, "split": "test", "evaluated_samples": 2, "available_samples": 1319,
        "details": {"inference_seconds": 3.0},
    }}, runtime=RUNTIME).document


def test_a_mole_accuracy_report_is_published_as_a_llima_run(tmp_path):
    compiled = tmp_path / "_compiled"
    registered_build(compiled, "qwen3_0_6b", "w4a16", ["model"])
    profile = compiled / "qwen3_0_6b/w4a16"
    manifest = profile / "model/deployment-manifest.json"
    manifest.write_text("{}")
    (profile / "compile-outputs.json").write_text(json.dumps({"outputs": [{
        "component_id": "model", "artifact_path": "model/deployment-manifest.json",
        "artifact_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }]}))
    calls, result = publish(tmp_path, "qwen3_0_6b", "w4a16", "accuracy", mole_report())
    assert result["run_type"] == "model_accuracy"
    created = next(body for _, path, body in calls if path == "/v1/runs")
    assert created["environment"]["toolchain_version"] == RUNTIME["llima"]
