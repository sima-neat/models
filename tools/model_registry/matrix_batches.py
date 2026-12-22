"""Matrix batches: a dynamic matrix split so that no GitHub Actions strategy expands past its limit.

GitHub expands one strategy into at most 256 jobs. A job whose matrix a run decides therefore expands a list of
batches, and calls a wrapper workflow whose own matrix expands one batch. Every batch starts at once.
"""

from __future__ import annotations

import json
from typing import Any

from .errors import ValidationError

# Below GitHub's 256, so a full rebuild (248 builds in December 2026) already runs in two batches.
MATRIX_BATCH_SIZE = 200
# GitHub fails a job whose outputs exceed 1,048,576 bytes as UTF-16. The rest is left for the job's other outputs.
JOB_OUTPUTS_BUDGET = 1_000_000


def compact_json(document: Any) -> str:
    return json.dumps(document, separators=(",", ":"))


def job_output_bytes(text: str) -> int:
    """The size GitHub counts for a job output."""
    return len(text.encode("utf-16-le"))


def split_matrix(matrix: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Split the matrix's entries, in order, into batches of at most MATRIX_BATCH_SIZE, and none empty.

    Each batch holds its entries as `builds`, its position, and its first and last model ID, which name its job.
    """
    entries = matrix["include"]
    starts = range(0, len(entries), MATRIX_BATCH_SIZE)
    batches = [entries[start : start + MATRIX_BATCH_SIZE] for start in starts]
    result = {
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
    used = job_output_bytes(compact_json(result))
    if used > JOB_OUTPUTS_BUDGET:
        raise ValidationError(
            f"{len(entries)} matrix entries in {len(batches)} batches take {used:,} bytes of job outputs counted as "
            f"UTF-16, above the budget of {JOB_OUTPUTS_BUDGET:,}: GitHub fails a job whose outputs exceed 1,048,576 "
            "bytes. Pass the entries through an artifact instead (agents/rules.md#limits)"
        )
    return result
