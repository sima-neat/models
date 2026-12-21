"""The GPU workflow runs the same reference script as a host and publishes only aggregate scores."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml
from model_report import genai_baseline, genai_reference

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "models/qwen3_5_4b/scripts/baseline_accuracy.py"


def test_workflow_keeps_the_dataset_role_out_of_model_execution():
    workflow = yaml.safe_load((ROOT / ".github/workflows/vulcan-model-reference-accuracy.yml").read_text())
    assert set(workflow[True]) == {"workflow_dispatch"}
    assert workflow[True]["workflow_dispatch"]["inputs"]["environment"]["default"] == "production"
    job = workflow["jobs"]["reference"]
    assert "AWS_ACCESS_KEY_ID" not in job["env"]
    (reader,) = [step for step in job["steps"] if step.get("id") == "reader"]
    assert not reader["with"]["output-env-credentials"]
    (download,) = [step for step in job["steps"] if "AWS_ACCESS_KEY_ID" in step.get("env", {})]
    assert "unpack_benchmark_datasets.sh" in download["run"]
    assert "baseline_accuracy.py" not in download["run"]
    (upload,) = [step for step in job["steps"] if "upload-artifact" in step.get("uses", "")]
    assert upload["if"] == "inputs.mode == 'score'"
    assert upload["with"]["path"].splitlines() == ["reference/reference-metrics.yaml", "reference/reference.json"]


def test_reference_job_names_the_cpu_and_gpu_runners():
    workflow = yaml.safe_load((ROOT / ".github/workflows/vulcan-model-reference-accuracy.yml").read_text())
    runs_on = workflow["jobs"]["reference"]["runs-on"]
    assert '["self-hosted","linux","arm64","{0}","ubuntu","default"]' in runs_on
    assert '["self-hosted","linux","amd64","{0}","gpu","runner-market-on-demand","{1}"]' in runs_on


@pytest.mark.parametrize(("mode", "succeeds"), [("datasets", True), ("validate", False), ("score", False)])
def test_only_model_execution_requires_a_gpu(tmp_path, mode, succeeds):
    for path, text in {
        "bin/nvidia-smi": "#!/bin/sh\nexit 9\n",
        "bin/python": "#!/bin/sh\necho profile=w8a8\n",
        "scripts/install_dataset_registry.sh": "#!/bin/sh\n",
        "models/example/scripts/baseline_accuracy.py": "",
    }.items():
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
        file.chmod(0o755)
    output = tmp_path / "output"
    env = dict(
        os.environ,
        PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}",
        MODEL_ID="example",
        MODE=mode,
        RUNNER_TEMP=str(tmp_path),
        DATASET_REGISTRY_ENVIRONMENT="staging",
        GITHUB_OUTPUT=str(output),
    )

    result = subprocess.run([ROOT / "scripts/prepare_reference_accuracy.sh"], cwd=tmp_path, env=env)

    assert result.returncode == (0 if succeeds else 9)
    assert output.exists() == succeeds


@pytest.mark.parametrize("mode", ["validate", "score"])
def test_reference_runner_passes_every_pin_and_only_publishes_scores(tmp_path, mode):
    model = tmp_path / "models/example/scripts"
    model.mkdir(parents=True)
    (model / "baseline_accuracy.py").write_text(
        "import json, sys, pathlib\n"
        "pathlib.Path('args.json').write_text(json.dumps(sys.argv[1:]))\n"
        "if '--validate-only' not in sys.argv:\n"
        "    pathlib.Path('reference').mkdir()\n"
        "    pathlib.Path('reference/reference.json').write_text('{}')\n"
        "    pathlib.Path('reference/reference-metrics.yaml').write_text('score: 0.8\\n')\n"
    )
    pins = [{"name": "gsm8k-val", "directory": "text data"}, {"name": "realworldqa-val", "directory": "images"}]
    (tmp_path / "pins.jsonl").write_text("".join(json.dumps(pin) + "\n" for pin in pins))
    summary = tmp_path / "summary"
    env = dict(os.environ, MODEL_ID="example", RUNNER_TEMP=str(tmp_path), MODE=mode, GITHUB_STEP_SUMMARY=str(summary))

    subprocess.run([ROOT / "scripts/run_reference_accuracy.sh", "huggingface"], cwd=tmp_path, env=env, check=True)

    args = ["--dataset", "gsm8k-val=text data", "--dataset", "realworldqa-val=images"]
    if mode == "validate":
        args.append("--validate-only")
        assert not summary.exists()
    else:
        assert "score: 0.8" in summary.read_text()
    assert json.loads((tmp_path / "args.json").read_text()) == [*args, "--output", "reference"]


@pytest.mark.parametrize("validate_only", [True, False])
def test_reference_uses_profile_settings_and_exports_only_aggregate_results(tmp_path, monkeypatch, validate_only):
    model = yaml.safe_load((SCRIPT.parents[1] / "model.yaml").read_text())
    pins = model["accuracy"]["datasets"]
    (tmp_path / "source.json").write_text("{}")
    (tmp_path / "config.json").write_text("{}")
    datasets = {f"{pin['id']}-{pin['variant']}": tmp_path for pin in pins}

    def evaluate(checkpoint, inputs, limits, output, **kwargs):
        assert checkpoint == tmp_path
        assert inputs == datasets
        assert limits == {f"{pin['id']}-{pin['variant']}": pin["samples"] for pin in pins}
        assert kwargs == {"image_size": (448, 448), "max_num_tokens": 4096, "validate_only": validate_only}
        if validate_only:
            return {}
        return {
            name: {
                "metrics": {"example": 0.75},
                "available_samples": 1500,
                "evaluated_samples": count,
                "split": "test",
                "details": {},
                "answers": ["private response"],
            }
            for name, count in limits.items()
        }

    monkeypatch.setattr(genai_baseline, "evaluate", evaluate)
    monkeypatch.setattr(genai_reference, "version", lambda package: "1.0")
    genai_reference.run(
        SCRIPT,
        repository="Qwen/Qwen3.5-4B",
        revision="a" * 40,
        checkpoint=tmp_path,
        datasets=datasets,
        output=tmp_path,
        validate_only=validate_only,
    )
    report = tmp_path / "reference.json"
    block = tmp_path / "reference-metrics.yaml"
    if validate_only:
        assert not report.exists() and not block.exists()
        return
    assert "private response" not in report.read_text()
    entries = yaml.safe_load(block.read_text())["reference_metrics"]
    assert entries == json.loads(report.read_text())["reference_metrics"]
    assert [entry["dataset"]["id"] for entry in entries] == [pin["id"] for pin in pins]
    assert all(entry["origin"] == "baseline" and "BF16" in entry["conditions"] for entry in entries)


@pytest.mark.parametrize(("count", "score"), [(79, 0.8), (80, float("nan")), (80, 81.0)])
def test_bad_baseline_cannot_be_copied_into_model_yaml(count, score):
    result = {"evaluated_samples": count, "available_samples": 1319, "metrics": {"gsm8k_exact_match": score}}
    with pytest.raises(ValueError, match="gsm8k"):
        genai_reference._entry({"id": "gsm8k", "samples": 80}, result, None)


@pytest.mark.parametrize("filename", ["reference.json", "reference-metrics.yaml"])
def test_a_validation_run_cannot_reuse_old_scores(tmp_path, filename):
    (tmp_path / filename).write_text("old score")
    with pytest.raises(SystemExit, match="fresh --output"):
        genai_reference.run(
            SCRIPT,
            repository="Qwen/Qwen3.5-4B",
            revision="a" * 40,
            checkpoint=tmp_path,
            datasets={},
            output=tmp_path,
            validate_only=True,
        )
    assert (tmp_path / filename).read_text() == "old score"
