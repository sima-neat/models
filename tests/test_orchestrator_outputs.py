from __future__ import annotations

import json
from pathlib import Path

import pytest
from model_registry.cli import main
from model_registry.errors import ValidationError
from model_registry.matrix_batches import MATRIX_BATCH_SIZE, job_output_bytes
from model_registry.orchestrator_outputs import authorization_outputs, plan_outputs


def build(model_id: str, **fields) -> dict:
    return {"model_id": model_id, "build_profile_id": "w8a8", "compile_invocation_id": "w8a8", **fields}


def read_outputs(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines())


def test_plan_outputs_count_both_matrices_and_summarize_every_benchmark_of_a_reused_build() -> None:
    plan = {
        "conversion_sources": {"modèle": {"s3_key": "k"}},
        "regression_profiles": [["a", "w8a8"], ["c", "w8a8"]],
        "compile": {"include": [build("a"), build("b")]},
        "benchmark": {
            "include": [
                build("c", target="modalix", stages=["performance", "accuracy"]),
                build("d", target="davinci", stages=["accuracy"]),
            ]
        },
    }

    compile_matrix, outputs, summary = plan_outputs(plan)

    assert json.loads(compile_matrix) == plan["compile"]
    # As `jq -c` wrote it: compact, with non-ASCII characters kept.
    assert outputs["conversion_sources"] == '{"modèle":{"s3_key":"k"}}'
    assert outputs["regression_profiles"] == '[["a","w8a8"],["c","w8a8"]]'
    assert outputs["compile_count"] == "2"
    assert outputs["benchmark_count"] == "1"
    assert outputs["candidate_count"] == "0"
    assert summary == [
        "Compile: 2 invocation(s).",
        "Benchmarks for reused builds: 1 invocation(s).",
        "- c/w8a8/w8a8: performance, accuracy",
        "- d/w8a8/w8a8: accuracy",
    ]


def test_authorization_outputs_the_matrix_in_batches_and_counts_elevated_requests() -> None:
    entries = [build(f"m{index:03d}", runner_class="default") for index in range(MATRIX_BATCH_SIZE)]
    entries.append(build("z", runner_class="large", build_on_demand=True))

    outputs, summary = authorization_outputs({"include": entries})

    batches = json.loads(outputs["compile_batches"])["include"]
    assert [entry for batch in batches for entry in batch["builds"]["include"]] == entries
    assert [batch["batch"] for batch in batches] == [1, 2]
    assert outputs["has_on_demand"] == "true"
    assert summary == [
        f"Authorized {MATRIX_BATCH_SIZE + 1} compile invocation(s) in 2 batch(es), including 1 elevated runner "
        "request(s).",
    ]


def test_plan_stages_writes_compile_matrix_outputs_and_summary_when_requested(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    plan = {
        "conversion_sources": {},
        "regression_profiles": [["a", "w8a8"]],
        "compile": {"include": [build("a")]},
        "benchmark": {"include": []},
        "catalog_found": False,
    }
    monkeypatch.setattr("model_registry.cli.plan_stages", lambda *args, **kwargs: plan)
    outputs = tmp_path / "outputs"
    outputs.write_text("compile_matrix_artifact=compile-matrix-1\n", encoding="utf-8")
    summary = tmp_path / "summary"
    compile_matrix = tmp_path / "compile-matrix.json"
    base_args = [
        "plan-stages",
        "--repository",
        str(tmp_path),
        "--compiler-version",
        "test",
        "--branch",
        "develop",
        "--offline",
    ]

    assert main(base_args) == 0
    assert json.loads(capsys.readouterr().out) == plan

    assert (
        main(
            [
                *base_args,
                "--compile-matrix",
                str(compile_matrix),
                "--github-output",
                str(outputs),
                "--github-summary",
                str(summary),
            ]
        )
        == 0
    )

    assert capsys.readouterr().out == ""
    assert (
        compile_matrix.read_text(encoding="utf-8")
        == '{"include":[{"model_id":"a","build_profile_id":"w8a8","compile_invocation_id":"w8a8"}]}\n'
    )
    assert read_outputs(outputs) == {
        "compile_matrix_artifact": "compile-matrix-1",
        "conversion_sources": "{}",
        "regression_profiles": '[["a","w8a8"]]',
        "compile_count": "1",
        "candidate_matrix": '{"include":[]}',
        "candidate_count": "0",
        "benchmark_batches": '{"include":[]}',
        "benchmark_count": "0",
    }
    assert (
        summary.read_text(encoding="utf-8")
        == "Compile: 1 invocation(s).\nBenchmarks for reused builds: 0 invocation(s).\n"
    )


def test_authorize_runner_matrix_writes_outputs_and_summary_when_requested(tmp_path: Path, capsys) -> None:
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"include": [build("a", requested_runner_class="default")]}), encoding="utf-8")
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "model_runner_approvals_schema_version": 3,
                "model_runner_approvals_revision": "0" * 64,
                "model_runner_approvals": [],
            }
        ),
        encoding="utf-8",
    )
    outputs, summary = tmp_path / "outputs", tmp_path / "summary"
    base_args = [
        "authorize-runner-matrix",
        "--matrix",
        str(matrix),
        "--vulcan-spec",
        str(spec),
        "--repository-name",
        "sima-neat/models",
    ]

    assert main(base_args) == 0
    authorized = json.loads(capsys.readouterr().out)
    assert len(authorized["include"]) == 1

    assert main([*base_args, "--github-output", str(outputs), "--github-summary", str(summary)]) == 0

    assert capsys.readouterr().out == ""
    assert set(read_outputs(outputs)) == {"compile_batches", "has_on_demand"}
    assert read_outputs(outputs)["has_on_demand"] == "false"
    assert summary.read_text(encoding="utf-8") == (
        "Authorized 1 compile invocation(s) in 1 batch(es), including 0 elevated runner request(s).\n"
    )


def test_plan_outputs_rejects_combined_outputs_above_job_outputs_budget(monkeypatch) -> None:
    plan = {
        "conversion_sources": {"model_a": {"s3_key": "k" * 200}},
        "regression_profiles": [["model_a", "w8a8"]],
        "compile": {"include": []},
        "benchmark": {"include": [build("model_a", target="modalix", stages=["accuracy"])]},
    }
    _, outputs, _ = plan_outputs(plan)
    combined = sum(job_output_bytes(value) for value in outputs.values())
    batches_only = job_output_bytes(outputs["benchmark_batches"])
    assert combined > batches_only

    # Between batches_only and combined: split_matrix passes, but the combined job-output check fails.
    monkeypatch.setattr("model_registry.orchestrator_outputs.JOB_OUTPUTS_BUDGET", combined - 1)
    with pytest.raises(ValidationError, match="plan job outputs take"):
        plan_outputs(plan)
