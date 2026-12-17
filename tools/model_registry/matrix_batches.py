"""Matrix batches: a dynamic matrix split so that no GitHub Actions strategy expands past its limit.

GitHub expands one strategy into at most 256 jobs. A job whose matrix a run decides therefore expands a list of
batches, and calls a wrapper workflow whose own matrix expands one batch. Every batch starts at once.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from .errors import ValidationError

# Any size up to GitHub's 256 works, because a run adds batches as it grows. At 200, a full rebuild of the
# 248 automatic builds of December 2026 already runs two batches, so CI uses several batches before the catalog
# needs them.
MATRIX_BATCH_SIZE = 200
# GitHub fails a job whose outputs together exceed 1,048,576 bytes, counted as UTF-16, so two bytes per ASCII
# character. The job turns red at "Complete job" and every later job reads its outputs as empty. The budget keeps
# 48,576 bytes for the short outputs, such as counts and names, that the check does not see.
JOB_OUTPUTS_BUDGET = 1_000_000


def compact_json(document: Any) -> str:
    return json.dumps(document, separators=(",", ":"))


def job_output_bytes(text: str) -> int:
    """The size GitHub counts for a job output."""
    return len(text.encode("utf-16-le"))


def split_matrix(matrix: dict[str, Any], *, other_outputs: Iterable[str] = ()) -> dict[str, list[dict[str, Any]]]:
    """Split the matrix's entries, in order, into batches of at most MATRIX_BATCH_SIZE, and none empty.

    Each batch holds its entries as `builds`, its position, and its first and last model ID, which name its job.
    `other_outputs` are the other outputs of the job that outputs the batches: they share its budget.
    """
    entries = matrix.get("include") if isinstance(matrix, dict) else None
    if not isinstance(entries, list) or not all(isinstance(entry, dict) and "model_id" in entry for entry in entries):
        raise ValidationError('a matrix to split must be {"include": [...]} with a model_id in every entry')
    starts = range(0, len(entries), MATRIX_BATCH_SIZE)
    batches = [entries[start:start + MATRIX_BATCH_SIZE] for start in starts]
    result = {"include": [
        {
            "batch": number,
            "of": len(batches),
            "first": batch[0]["model_id"],
            "last": batch[-1]["model_id"],
            "builds": {"include": batch},
        }
        for number, batch in enumerate(batches, start=1)
    ]}
    used = job_output_bytes(compact_json(result)) + sum(job_output_bytes(text) for text in other_outputs)
    if used > JOB_OUTPUTS_BUDGET:
        raise ValidationError(
            f"{len(entries)} matrix entries in {len(batches)} batches, with the job's other outputs, take {used:,} "
            f"bytes of job outputs counted as UTF-16, above the budget of {JOB_OUTPUTS_BUDGET:,}: GitHub fails a "
            "job whose outputs exceed 1,048,576 bytes. Pass the entries through an artifact, as "
            "agents/references/ci-flow.md describes under matrix batches"
        )
    return result
