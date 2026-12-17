from __future__ import annotations

import json
from pathlib import Path

import pytest
from model_registry.cli import main
from model_registry.errors import ValidationError
from model_registry.matrix_batches import (
    JOB_OUTPUTS_BUDGET,
    MATRIX_BATCH_SIZE,
    compact_json,
    job_output_bytes,
    split_matrix,
)

# GitHub expands one strategy into at most this many jobs.
GITHUB_STRATEGY_LIMIT = 256
N = MATRIX_BATCH_SIZE


def matrix(count: int, padding: int = 0) -> dict:
    return {"include": [
        {"model_id": f"model_{index:04d}", "build_profile_id": "w8a8", "padding": "x" * padding}
        for index in range(count)
    ]}


def test_batch_size_stays_within_the_strategy_limit() -> None:
    assert 0 < MATRIX_BATCH_SIZE <= GITHUB_STRATEGY_LIMIT


@pytest.mark.parametrize(("count", "sizes"), [
    (0, []),
    (1, [1]),
    (N, [N]),
    (N + 1, [N, 1]),
    (2 * N, [N, N]),
    (2 * N + 1, [N, N, 1]),
    # The issue's counts: 256 and 512 are GitHub's limit and twice it.
    (256, [N, 256 - N]),
    (257, [N, 257 - N]),
    (512, [N, N, 512 - 2 * N]),
    (513, [N, N, 513 - 2 * N]),
    (600, [N, N, N]),
])
def test_every_entry_runs_exactly_once_in_order_in_batches_one_strategy_expands(count, sizes) -> None:
    original = matrix(count)

    batches = split_matrix(original)["include"]

    assert [len(batch["builds"]["include"]) for batch in batches] == sizes
    assert all(0 < size <= GITHUB_STRATEGY_LIMIT for size in sizes)
    assert [entry for batch in batches for entry in batch["builds"]["include"]] == original["include"]
    assert [(batch["batch"], batch["of"]) for batch in batches] == [(number, len(sizes)) for number in
                                                                    range(1, len(sizes) + 1)]


def test_an_empty_matrix_has_no_batch() -> None:
    # GitHub fails a run whose strategy expands an empty matrix, so the outer jobs keep their count guards.
    assert split_matrix({"include": []}) == {"include": []}


def test_each_batch_names_its_first_and_last_model() -> None:
    batches = split_matrix(matrix(N + 2))["include"]

    assert [(batch["first"], batch["last"]) for batch in batches] == [
        ("model_0000", f"model_{N - 1:04d}"), (f"model_{N:04d}", f"model_{N + 1:04d}"),
    ]


def test_the_largest_output_within_the_budget_passes_and_one_character_more_fails() -> None:
    document = matrix(N + 1, padding=1000)
    # Shrink the other output until the batches and it fill the budget exactly.
    used = job_output_bytes(compact_json(split_matrix(document)))
    filler = "a" * ((JOB_OUTPUTS_BUDGET - used) // 2)

    assert split_matrix(document, other_outputs=[filler])
    with pytest.raises(ValidationError, match="above the budget of 1,000,000"):
        split_matrix(document, other_outputs=[filler + "a"])


def test_other_outputs_of_the_job_count_against_its_budget() -> None:
    # The plan job outputs conversion_sources beside the benchmark batches.
    document = matrix(10)
    conversions = "c" * (JOB_OUTPUTS_BUDGET // 2)

    with pytest.raises(ValidationError, match="10 matrix entries in 1 batches"):
        split_matrix(document, other_outputs=[conversions])


def test_job_outputs_are_counted_as_utf16() -> None:
    # GitHub fails two outputs of 300,000 ASCII characters (1.2 MB as UTF-16), though they are 600 KB as UTF-8.
    assert job_output_bytes("a" * 300_000) == 600_000
    assert job_output_bytes("é") == 2
    assert job_output_bytes("\N{GRINNING FACE}") == 4


def test_a_run_of_real_entry_sizes_fits_the_budget() -> None:
    # An authorized compile entry took 538 to 677 characters on develop in December 2026. 768 builds of the
    # average 567 passed in a sandbox run, and 900 of 586 failed with "Job outputs exceed 1,048,576 bytes".
    assert split_matrix(matrix(768, padding=567 - len(compact_json(matrix(1)["include"][0]))))
    with pytest.raises(ValidationError):
        split_matrix(matrix(900, padding=586 - len(compact_json(matrix(1)["include"][0]))))


@pytest.mark.parametrize("document", [[], {"include": {}}, {"include": [{"build_profile_id": "w8a8"}]}])
def test_only_a_matrix_of_models_splits(document) -> None:
    with pytest.raises(ValidationError, match="model_id in every entry"):
        split_matrix(document)


def test_split_matrix_command_counts_each_other_output_file(tmp_path: Path, capsys) -> None:
    source = tmp_path / "matrix.json"
    source.write_text(json.dumps(matrix(N + 1)), encoding="utf-8")
    other = tmp_path / "conversion-sources.json"
    other.write_text("{}\n", encoding="utf-8")

    assert main(["split-matrix", "--matrix", str(source), "--other-output", str(other)]) == 0
    printed = capsys.readouterr().out
    assert json.loads(printed) == split_matrix(matrix(N + 1))
    # Compact, as GitHub stores it in the output.
    assert printed == compact_json(split_matrix(matrix(N + 1))) + "\n"

    other.write_text("c" * (JOB_OUTPUTS_BUDGET // 2), encoding="utf-8")
    assert main(["split-matrix", "--matrix", str(source), "--other-output", str(other)]) == 2
    assert "above the budget" in capsys.readouterr().err


def test_split_matrix_command_rejects_an_unreadable_matrix(tmp_path: Path, capsys) -> None:
    source = tmp_path / "matrix.json"
    source.write_text("{", encoding="utf-8")

    assert main(["split-matrix", "--matrix", str(source)]) == 2
    assert "could not read the matrix to split" in capsys.readouterr().err
