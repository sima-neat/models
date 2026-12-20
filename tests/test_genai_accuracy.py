"""Accuracy of the models MoLE measures: nested seeded questions across models, and reports LLiMa publishes."""

import ast
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from model_registry.benchmark_declarations import benchmark_runner
from model_registry.model import load_models
from model_report import from_accuracy, genai_accuracy
from model_report.generation_benchmark import DATASET_ARCHIVES

from tests.test_report_publication import publish, registered_build

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = {"llima": "0.7.0+test", "mole": "0.6.0+test", "build": {}}
# The rows of each archive, as its source.json records them.
QUESTIONS = {"gsm8k-val": 1319, "ifeval-val": 541, "realworldqa-val": 765, "ocrbench-val": 1000, "mmstar-val": 1500}


def genai_models() -> list[dict]:
    models = [
        model for model in load_models(ROOT).values() if "accuracy" in model and benchmark_runner(model) == "mole"
    ]
    assert models
    return models


def script(model_id: str) -> Path:
    return ROOT / "models" / model_id / "scripts" / "accuracy.py"


def code_without_docstring(path: Path) -> str:
    module = ast.parse(path.read_text(encoding="utf-8"))
    return ast.dump(ast.Module(body=module.body[1:], type_ignores=[]))


def test_every_model_scores_one_archive_and_nested_questions_of_each_dataset():
    """One archive per dataset, and a model with fewer samples answers a subset of another model's questions."""
    pins = defaultdict(set)
    limits = defaultdict(set)
    for model in genai_models():
        for name, dataset in model["accuracy"]["datasets"].items():
            pins[name].add((dataset["sha256"], dataset["size_bytes"]))
            limits[name].add(dataset.get("samples"))
    assert set(pins) <= set(genai_accuracy.SCORERS)
    assert all(len(pin) == 1 for pin in pins.values()), dict(pins)
    for name, counts in limits.items():
        subsets = sorted((genai_accuracy.sample(QUESTIONS[name], count) for count in counts), key=len)
        for smaller, larger in zip(subsets, subsets[1:]):
            assert set(smaller) <= set(larger), (name, len(smaller), len(larger))


def test_every_model_runs_the_same_script():
    """Every LLM's and VLM's accuracy.py passes model.yaml's datasets to genai_accuracy.evaluate with the same code."""
    code = {code_without_docstring(script(model["id"])) for model in genai_models()}
    assert len(code) == 1
    assert "evaluate" in next(iter(code))


def test_accuracy_scores_the_archive_performance_measures():
    """A model's accuracy and its performance dataset workloads read the same Dataset Registry archive."""
    for model in genai_models():
        for dataset in model["accuracy"]["datasets"].values():
            if dataset["id"] not in DATASET_ARCHIVES:
                continue
            _, sha256, size = DATASET_ARCHIVES[dataset["id"]]
            assert (dataset["sha256"], dataset["size_bytes"]) == (sha256, size), model["id"]


def test_the_subset_is_seeded_and_a_full_limit_keeps_the_upstream_order():
    chosen = genai_accuracy.sample(1319, 200)
    assert chosen == genai_accuracy.sample(1319, 200)
    assert len(set(chosen)) == 200 and max(chosen) < 1319
    assert genai_accuracy.sample(765, None) == genai_accuracy.sample(765, 765) == list(range(765))


def test_sample_rejects_a_limit_larger_than_the_split():
    with pytest.raises(ValueError, match="cannot select 3 samples from 2"):
        genai_accuracy.sample(2, 3)


@pytest.mark.parametrize(("native", "requested", "expected"), [
    ([1, 106, 50], [1, 42], [1, 42, 50, 106]),
    ([151643, 151645], [151645], [151643, 151645]),
    (1, [42], [1, 42]),
])
def test_text_generation_keeps_native_and_requested_stops_per_request(tmp_path, native, requested, expected):
    devkit = tmp_path / "devkit"
    devkit.mkdir()
    (devkit / "generation_config.json").write_text(json.dumps({"eos_token_id": native}))
    infer = Mock()
    lm = SimpleNamespace(_zmq_infer=infer)

    with genai_accuracy._native_stops(lm, tmp_path):
        result = lm._zmq_infer(tensor=1, request_type="generate", stop_token_ids=requested, max_num_tokens=512)
        lm._zmq_infer(2, "generate", stop_token_ids=[])
        lm._zmq_infer(3, "model_call")
        lm._zmq_infer(4, "generate_for_perf", stop_token_ids=[42])

    assert lm._zmq_infer is infer
    assert result is infer.return_value
    assert infer.call_args_list == [
        call(1, "generate", stop_token_ids=expected, max_num_tokens=512),
        call(2, "generate", stop_token_ids=sorted(native) if isinstance(native, list) else [native]),
        call(3, "model_call"),
        call(4, "generate_for_perf", stop_token_ids=[42]),
    ]


def test_a_question_naming_several_images_keeps_its_tags_as_plain_text():
    """MMStar row 1305 names two images MMStar joins into one, and a question with one tag keeps it for MoLE."""
    several = {"question": "Given the data.<image 1>With L1 regularization.<image 2>Which option is correct?"}
    one = {"question": "<image 1> Which statement is most accurate?"}
    assert genai_accuracy.image_tags_as_text(several) == {
        "question": "Given the data.image 1With L1 regularization.image 2Which option is correct?"
    }
    assert genai_accuracy.image_tags_as_text(one) == one


def test_evaluate_rejects_a_dataset_it_has_no_scorer_for(tmp_path):
    with pytest.raises(ValueError, match="no scorer for imagenet-2012-val"):
        genai_accuracy.evaluate(tmp_path, {"imagenet-2012-val": tmp_path}, {}, tmp_path / "out")


@pytest.mark.parametrize(("limits", "message"), [
    ({"ifeval-val": 1}, "No dataset for limits.*ifeval-val"),
    ({"gsm8k-val": 0}, "gsm8k-val.*positive"),
    ({"gsm8k-val": -1}, "gsm8k-val.*positive"),
    ({"gsm8k-val": 1.5}, "gsm8k-val.*positive"),
    ({"gsm8k-val": True}, "gsm8k-val.*positive"),
])
def test_evaluate_rejects_bad_limits_before_scoring(tmp_path, limits, message):
    with pytest.raises(ValueError, match=message):
        genai_accuracy.evaluate(tmp_path, {"gsm8k-val": tmp_path}, limits, tmp_path / "out")

    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("limit", ["gsm8k-val", "gsm8k-val=0", "gsm8k-val=all", "=80"])
def test_a_script_rejects_a_limit_that_names_no_dataset_and_count(tmp_path, limit):
    spec = importlib.util.spec_from_file_location("accuracy", script("qwen3_1_7b"))
    accuracy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(accuracy)
    with pytest.raises(SystemExit):
        accuracy.main(["--deployment", str(tmp_path), "--dataset", f"gsm8k-val={tmp_path}",
                       "--output", str(tmp_path / "out"), "--limit", limit])


def mole_report() -> dict:
    return from_accuracy({"gsm8k-val": {
        "metrics": {"gsm8k_exact_match": 0.5}, "split": "test", "evaluated_samples": 2, "available_samples": 1319,
        "details": {"inference_seconds": 3.0},
    }}, runtime=RUNTIME).document


def test_a_mole_accuracy_report_is_published_as_a_llima_run(tmp_path):
    compiled = tmp_path / "_compiled"
    registered_build(compiled, "qwen3_1_7b", "w4a16", ["model"])
    profile = compiled / "qwen3_1_7b/w4a16"
    manifest = profile / "model/deployment-manifest.json"
    manifest.write_text("{}")
    (profile / "compile-outputs.json").write_text(json.dumps({"outputs": [{
        "component_id": "model", "artifact_path": "model/deployment-manifest.json",
        "artifact_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }]}))
    calls, result = publish(tmp_path, "qwen3_1_7b", "w4a16", "accuracy", mole_report())
    assert result["run_type"] == "model_accuracy"
    created = next(body for _, path, body in calls if path == "/v1/runs")
    assert created["environment"]["toolchain_version"] == RUNTIME["llima"]
