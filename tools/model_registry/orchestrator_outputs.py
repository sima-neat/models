"""Build the outputs and step summaries of the orchestrator's plan and authorization jobs.

Dynamic matrices that can exceed GitHub Actions' 256-job strategy limit leave as batches (`split_matrix`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .cli import JOB_OUTPUTS_BUDGET
from .errors import ValidationError

# Below GitHub's 256-job limit so a full rebuild already exercises multiple batches.
MATRIX_BATCH_SIZE = 200
# Benchmarks run on Modalix boards only.
BENCHMARK_TARGET = "modalix"
# Fields that vulcan-model-benchmark-batch.yml reads from each benchmark entry.
BENCHMARK_FIELDS = ("model_id", "build_profile_id", "compile_invocation_id", "stages")
# LLiMa builds publish their own candidates, so the multi-invocation candidate job skips them.
LLIMA_RUNNER_SCRIPT = "scripts/run_llima_compilation.sh"


@dataclass(frozen=True)
class PlanOutputs:
    compile_matrix: str
    outputs: dict[str, str]
    summary: list[str]


def _compact_json(document: Any) -> str:
    return json.dumps(document, separators=(",", ":"), ensure_ascii=False)


def job_output_bytes(text: str) -> int:
    """Return the UTF-16 byte count GitHub Actions measures for a job output."""
    return len(text.encode("utf-16-le"))


def split_matrix(matrix: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Split matrix entries in order into non-empty batches of at most MATRIX_BATCH_SIZE."""
    entries = matrix["include"]
    batches = [entries[start : start + MATRIX_BATCH_SIZE] for start in range(0, len(entries), MATRIX_BATCH_SIZE)]

    return {
        "include": [
            {
                "batch": number,
                "of": len(batches),
                "first": batch[0]["model_id"],
                "last": batch[-1]["model_id"],
                "builds": {"include": batch},
            }
            for number, batch in enumerate(batches, start=1)
        ]
    }


def _require_outputs_fit_budget(outputs: dict[str, str], job_name: str) -> None:
    used = sum(job_output_bytes(value) for value in outputs.values())
    if used > JOB_OUTPUTS_BUDGET:
        raise ValidationError(
            f"{job_name} job outputs take {used:,} bytes counted as UTF-16, above the budget of "
            f"{JOB_OUTPUTS_BUDGET:,}: GitHub fails a job whose outputs exceed 1,048,576 bytes "
            "(agents/rules.md#limits)"
        )


def plan_outputs(plan: dict[str, Any]) -> PlanOutputs:
    """Build the compile matrix file, job outputs, and step summary for the orchestrator plan job."""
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
        "conversion_sources": _compact_json(plan["conversion_sources"]),
        "regression_profiles": _compact_json(plan.get("regression_profiles", [])),
        "compile_count": str(compile_count),
        "candidate_matrix": _compact_json(candidate_matrix),
        "candidate_count": str(len(candidate_matrix["include"])),
        "benchmark_batches": _compact_json(split_matrix(benchmark_matrix)),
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

    return PlanOutputs(compile_matrix=_compact_json(compile_matrix), outputs=outputs, summary=summary)


def authorization_outputs(authorized: dict[str, Any]) -> tuple[dict[str, str], list[str]]:
    """Build the job outputs and step summary for authorize-runner-classes."""
    entries = authorized["include"]
    batches = split_matrix(authorized)
    elevated = sum(1 for entry in entries if entry.get("runner_class") != "default")

    outputs = {
        "compile_batches": _compact_json(batches),
        "has_on_demand": "true" if any(entry.get("build_on_demand") is True for entry in entries) else "false",
    }
    _require_outputs_fit_budget(outputs, "authorize-runner-classes")

    summary = [
        f"Authorized {len(entries)} compile invocation(s) in {len(batches['include'])} batch(es), including "
        f"{elevated} elevated runner request(s).",
    ]

    return outputs, summary
