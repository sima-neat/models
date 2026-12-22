"""The outputs and summaries of the orchestrator jobs that decide what a run compiles and benchmarks.

`plan` outputs what `plan-stages` decided, and `authorize-runner-classes` outputs the authorized compile matrix. Each
matrix that can pass GitHub's 256 jobs per strategy leaves as batches (`matrix_batches.py`). A job output is one line
of `name=value` in GITHUB_OUTPUT, and a summary line is Markdown in GITHUB_STEP_SUMMARY.
"""

from __future__ import annotations

import json
from typing import Any

from .errors import ValidationError
from .matrix_batches import JOB_OUTPUTS_BUDGET, compact_json, job_output_bytes, split_matrix

# Benchmarks run on Modalix boards only.
BENCHMARK_TARGET = "modalix"
# The fields of a build that one benchmark call reads. The benchmark batch wrapper passes each as an input.
BENCHMARK_FIELDS = ("model_id", "build_profile_id", "compile_invocation_id", "stages")
# A LLiMa build publishes its own candidate, so the candidate matrix leaves it out.
LLIMA_RUNNER_SCRIPT = "scripts/run_llima_compilation.sh"


def _unescaped_json(document: Any) -> str:
    """Compact JSON with non-ASCII characters kept, as `jq -c` wrote these outputs before."""
    return json.dumps(document, separators=(",", ":"), ensure_ascii=False)


def _require_outputs_fit_budget(outputs: dict[str, str], job_name: str) -> None:
    """Reject combined job outputs that exceed JOB_OUTPUTS_BUDGET counted as UTF-16."""
    used = sum(job_output_bytes(value) for value in outputs.values())
    if used > JOB_OUTPUTS_BUDGET:
        raise ValidationError(
            f"{job_name} job outputs take {used:,} bytes counted as UTF-16, above the budget of "
            f"{JOB_OUTPUTS_BUDGET:,}: GitHub fails a job whose outputs exceed 1,048,576 bytes "
            "(agents/rules.md#limits)"
        )


def plan_outputs(plan: dict[str, Any]) -> tuple[str, dict[str, str], list[str]]:
    """Return the compile matrix as the file the plan job uploads, the plan job's outputs, and its summary lines.

    The compile matrix outgrows one environment variable, so it goes to a file and not to an output.
    """
    compile_matrix = plan["compile"]
    benchmark_matrix = {
        "include": [
            {field: entry.get(field) for field in BENCHMARK_FIELDS}
            for entry in plan["benchmark"]["include"]
            if entry.get("target") == BENCHMARK_TARGET
        ]
    }
    candidates: dict[tuple[str, str], list[str]] = {}
    for entry in compile_matrix["include"]:
        if entry.get("build_on_demand") and entry.get("runner_script") != LLIMA_RUNNER_SCRIPT:
            key = (entry["model_id"], entry["build_profile_id"])
            candidates.setdefault(key, []).append(entry["compile_invocation_id"])
    candidate_matrix = {
        "include": [
            {"model_id": model_id, "build_profile_id": profile_id, "invocations": invocations}
            for (model_id, profile_id), invocations in sorted(candidates.items())
        ]
    }
    compile_count = len(compile_matrix["include"])
    benchmark_count = len(benchmark_matrix["include"])
    outputs = {
        "conversion_sources": _unescaped_json(plan["conversion_sources"]),
        "regression_profiles": _unescaped_json(plan.get("regression_profiles", [])),
        "compile_count": str(compile_count),
        "candidate_matrix": _unescaped_json(candidate_matrix),
        "candidate_count": str(len(candidate_matrix["include"])),
        "benchmark_batches": compact_json(split_matrix(benchmark_matrix)),
        "benchmark_count": str(benchmark_count),
    }
    _require_outputs_fit_budget(outputs, "plan")
    summary = [
        f"Compile: {compile_count} invocation(s).",
        f"Benchmarks for reused builds: {benchmark_count} invocation(s).",
        *(
            f"- {entry['model_id']}/{entry['build_profile_id']}/{entry['compile_invocation_id']}: "
            + ", ".join(entry["stages"])
            for entry in plan["benchmark"]["include"]
        ),
    ]
    return _unescaped_json(compile_matrix), outputs, summary


def authorization_outputs(authorized: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    """Return authorize-runner-classes' outputs and summary line for the authorized compile matrix.

    `compile` expands the batches, and `initialize-catalog` reads whether any build is on demand.
    """
    entries = authorized["include"]
    batches = split_matrix(authorized)
    elevated = sum(1 for entry in entries if entry.get("runner_class") != "default")
    outputs = {
        "compile_batches": compact_json(batches),
        "has_on_demand": "true" if any(entry.get("build_on_demand") is True for entry in entries) else "false",
    }
    _require_outputs_fit_budget(outputs, "authorize-runner-classes")
    summary = [
        f"Authorized {len(entries)} compile invocation(s) in {len(batches['include'])} batch(es), including "
        f"{elevated} elevated runner request(s).",
    ]
    return outputs, summary
