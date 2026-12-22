from __future__ import annotations

import json
from pathlib import Path

import pytest
from model_registry.cli import main
from model_registry.errors import ValidationError
from model_registry.orchestrator_outputs import (
    BENCHMARK_FIELDS,
    MATRIX_BATCH_SIZE,
    authorization_outputs,
    job_output_bytes,
    plan_outputs,
    split_matrix,
)

N = MATRIX_BATCH_SIZE


def build(model_id: str, **fields) -> dict:
    return {"model_id": model_id, "build_profile_id": "w8a8", "compile_invocation_id": "w8a8", **fields}


def read_outputs(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines())


@pytest.mark.parametrize(
    ("count", "sizes"),
    [
        (0, []),
        (1, [1]),
        (N, [N]),
        (N + 1, [N, 1]),
        # Boundary counts around GitHub Actions' 256-job matrix cap and twice it.
        (255, [N, 255 - N]),
        (256, [N, 256 - N]),
        (257, [N, 257 - N]),
        (512, [N, N, 512 - 2 * N]),
        (513, [N, N, 513 - 2 * N]),
    ],
)
def test_split_matrix_keeps_every_entry_once_in_order_within_the_batch_size(count: int, sizes: list[int]) -> None:
    entries = [build(f"model_{index:04d}") for index in range(count)]

    batches = split_matrix({"include": entries})["include"]

    assert [len(batch["builds"]["include"]) for batch in batches] == sizes
    assert [entry for batch in batches for entry in batch["builds"]["include"]] == entries
    assert [(batch["batch"], batch["of"]) for batch in batches] == [
        (number, len(sizes)) for number in range(1, len(sizes) + 1)
    ]
    if batches:
        assert batches[0]["first"] == "model_0000"
        assert batches[-1]["last"] == f"model_{count - 1:04d}"


def test_plan_outputs_filters_modalix_benchmarks_and_summarizes_reused_builds() -> None:
    reused = [
        build(f"m{index:03d}", target="modalix", stages=["performance", "accuracy"]) for index in range(2 * N + 1)
    ]
    plan = {
        "conversion_sources": {"modèle": {"s3_key": "k"}},
        "regression_profiles": [["a", "w8a8"], ["m000", "w8a8"]],
        "compile": {"include": [build("a"), build("b")]},
        "benchmark": {
            "include": [
                *reused,
                build("d", target="davinci", stages=["accuracy"]),
            ]
        },
    }

    planned = plan_outputs(plan)

    assert json.loads(planned.compile_matrix) == plan["compile"]
    assert planned.outputs["conversion_sources"] == '{"modèle":{"s3_key":"k"}}'
    assert planned.outputs["regression_profiles"] == '[["a","w8a8"],["m000","w8a8"]]'
    assert planned.outputs["compile_count"] == "2"
    assert planned.outputs["benchmark_count"] == str(len(reused))
    assert planned.outputs["candidate_count"] == "0"
    batches = json.loads(planned.outputs["benchmark_batches"])["include"]
    assert [len(batch["builds"]["include"]) for batch in batches] == [N, N, 1]
    assert [entry for batch in batches for entry in batch["builds"]["include"]] == [
        {field: entry[field] for field in BENCHMARK_FIELDS} for entry in reused
    ]
    assert planned.summary[:3] == [
        "Compile: 2 invocation(s).",
        f"Benchmarks for reused builds: {len(reused)} invocation(s).",
        "- m000/w8a8/w8a8: performance, accuracy",
    ]
    assert planned.summary[-1] == "- d/w8a8/w8a8: accuracy"


@pytest.mark.parametrize(("on_demand", "expected_flag"), [(False, "false"), (True, "true")])
def test_authorization_outputs_batches_entries_and_reports_elevated_and_on_demand_builds(
    on_demand: bool, expected_flag: str
) -> None:
    entries = [build(f"m{index:03d}", runner_class="default") for index in range(N)]
    entries.append(build("z", runner_class="large", build_on_demand=on_demand))

    outputs, summary = authorization_outputs({"include": entries})

    batches = json.loads(outputs["compile_batches"])["include"]
    assert [entry for batch in batches for entry in batch["builds"]["include"]] == entries
    assert [batch["batch"] for batch in batches] == [1, 2]
    assert outputs["has_on_demand"] == expected_flag
    assert summary == [
        f"Authorized {N + 1} compile invocation(s) in 2 batch(es), including 1 elevated runner request(s).",
    ]


def test_job_outputs_budget_counts_utf16_bytes_across_all_outputs(monkeypatch) -> None:
    plan = {
        "conversion_sources": {"modèle": {"s3_key": "k" * 200}},
        "regression_profiles": [["model_a", "w8a8"]],
        "compile": {"include": []},
        "benchmark": {"include": [build("model_a", target="modalix", stages=["accuracy"])]},
    }
    outputs = plan_outputs(plan).outputs
    combined = sum(job_output_bytes(value) for value in outputs.values())
    assert job_output_bytes("é") == 2

    monkeypatch.setattr("model_registry.orchestrator_outputs.JOB_OUTPUTS_BUDGET", combined)
    assert plan_outputs(plan)

    monkeypatch.setattr("model_registry.orchestrator_outputs.JOB_OUTPUTS_BUDGET", combined - 1)
    with pytest.raises(ValidationError, match=f"plan job outputs take {combined:,} bytes"):
        plan_outputs(plan)


def test_plan_stages_writes_files_only_when_output_flags_are_given(tmp_path: Path, monkeypatch, capsys) -> None:
    plan = {
        "conversion_sources": {},
        "regression_profiles": [["a", "w8a8"]],
        "compile": {"include": [build("a")]},
        "benchmark": {"include": []},
        "catalog_found": False,
    }
    monkeypatch.setattr("model_registry.cli.plan_stages", lambda *args, **kwargs: plan)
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
    outputs = tmp_path / "outputs"
    outputs.write_text("compile_matrix_artifact=compile-matrix-1\n", encoding="utf-8")
    summary, compile_matrix = tmp_path / "summary", tmp_path / "compile-matrix.json"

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
    assert json.loads(compile_matrix.read_text(encoding="utf-8")) == plan["compile"]
    written = read_outputs(outputs)
    assert written["compile_matrix_artifact"] == "compile-matrix-1"
    assert written["compile_count"] == "1"
    assert "Compile: 1 invocation(s)." in summary.read_text(encoding="utf-8")


def test_authorize_runner_matrix_writes_files_only_when_output_flags_are_given(tmp_path: Path, capsys) -> None:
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
    assert len(json.loads(capsys.readouterr().out)["include"]) == 1

    assert main([*base_args, "--github-output", str(outputs), "--github-summary", str(summary)]) == 0
    assert capsys.readouterr().out == ""
    assert set(read_outputs(outputs)) == {"compile_batches", "has_on_demand"}
    assert "Authorized 1 compile invocation(s) in 1 batch(es)" in summary.read_text(encoding="utf-8")
