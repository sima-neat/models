from __future__ import annotations

from pathlib import Path

import pytest
from model_registry.cli import main
from model_registry.errors import ValidationError
from model_registry.matrix_batches import MATRIX_BATCH_SIZE, compact_json, job_output_bytes, split_matrix

N = MATRIX_BATCH_SIZE


def matrix(count: int, padding: int = 0) -> dict:
    return {"include": [
        {"model_id": f"model_{index:04d}", "build_profile_id": "w8a8", "padding": "x" * padding}
        for index in range(count)
    ]}


@pytest.mark.parametrize(("count", "sizes"), [
    (0, []),
    (1, [1]),
    (N, [N]),
    (N + 1, [N, 1]),
    # The issue's counts: 256 and 512 are GitHub's limit and twice it.
    (256, [N, 256 - N]),
    (257, [N, 257 - N]),
    (512, [N, N, 512 - 2 * N]),
    (513, [N, N, 513 - 2 * N]),
])
def test_every_entry_runs_exactly_once_in_order_in_batches_one_strategy_expands(count, sizes) -> None:
    original = matrix(count)

    batches = split_matrix(original)["include"]

    assert [len(batch["builds"]["include"]) for batch in batches] == sizes
    assert [entry for batch in batches for entry in batch["builds"]["include"]] == original["include"]
    assert [(batch["batch"], batch["of"]) for batch in batches] == [
        (number, len(sizes)) for number in range(1, len(sizes) + 1)
    ]


def test_an_empty_matrix_has_no_batch() -> None:
    # GitHub fails a run whose strategy expands an empty matrix, so the outer jobs keep their count guards.
    assert split_matrix({"include": []}) == {"include": []}


def test_each_batch_names_its_first_and_last_model() -> None:
    batches = split_matrix(matrix(N + 2))["include"]

    assert [(batch["first"], batch["last"]) for batch in batches] == [
        ("model_0000", f"model_{N - 1:04d}"), (f"model_{N:04d}", f"model_{N + 1:04d}"),
    ]


def test_batches_that_fill_the_budget_exactly_pass(monkeypatch) -> None:
    document = matrix(N + 1, padding=1000)
    monkeypatch.setattr("model_registry.matrix_batches.JOB_OUTPUTS_BUDGET", job_output_bytes(
        compact_json(split_matrix(document))
    ))

    assert split_matrix(document)


def test_batches_one_byte_above_the_budget_fail(monkeypatch) -> None:
    document = matrix(N + 1, padding=1000)
    used = job_output_bytes(compact_json(split_matrix(document)))
    monkeypatch.setattr("model_registry.matrix_batches.JOB_OUTPUTS_BUDGET", used - 1)

    with pytest.raises(ValidationError, match=f"{N + 1} matrix entries in 2 batches take {used:,} bytes"):
        split_matrix(document)


def test_split_matrix_command_rejects_an_unreadable_matrix(tmp_path: Path, capsys) -> None:
    source = tmp_path / "matrix.json"
    source.write_text("{", encoding="utf-8")

    assert main(["split-matrix", "--matrix", str(source)]) == 2

    assert "could not read the matrix to split" in capsys.readouterr().err
