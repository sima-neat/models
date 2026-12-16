from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


@pytest.fixture
def scorer(load_script: Callable[[str], ModuleType]) -> ModuleType:
    return load_script("accuracy")


def test_pairs_keep_their_official_fold_and_label(tmp_path: Path, scorer: ModuleType) -> None:
    (tmp_path / "pairs.tsv").write_text(
        "0\tsame\tAbel_Pacheco/Abel_Pacheco_0001.png\tAbel_Pacheco/Abel_Pacheco_0004.png\n"
        "9\tdifferent\tAbdel_Madi/Abdel_Madi_0001.png\tAbdul_Rahman/Abdul_Rahman_0001.png\n"
    )

    pairs = scorer.read_pairs(tmp_path)

    assert pairs == [
        scorer.Pair(0, True, "Abel_Pacheco/Abel_Pacheco_0001.png", "Abel_Pacheco/Abel_Pacheco_0004.png"),
        scorer.Pair(9, False, "Abdel_Madi/Abdel_Madi_0001.png", "Abdul_Rahman/Abdul_Rahman_0001.png"),
    ]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("0\tmatch\ta.png\tb.png\n1\tsame\tc.png\td.png\n", "line 1 must hold fold, same or different"),
        ("0\tsame\ta.png\n1\tsame\tc.png\td.png\n", "line 1 must hold fold"),
        ("0\tsame\ta.png\tb.png\n0\tdifferent\tc.png\td.png\n", "at least two folds"),
    ],
)
def test_pairs_file_must_hold_labelled_pairs_of_several_folds(
    tmp_path: Path, scorer: ModuleType, content: str, message: str
) -> None:
    (tmp_path / "pairs.tsv").write_text(content)

    with pytest.raises(ValueError, match=message):
        scorer.read_pairs(tmp_path)


def test_squared_distance_of_unit_embeddings_is_two_minus_twice_the_cosine(scorer: ModuleType) -> None:
    embeddings = {
        "a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0]), "c": np.array([0.6, 0.8]), "d": np.array([-1.0, 0.0]),
    }  # fmt: skip
    pairs = [scorer.Pair(0, True, "a", "a"), scorer.Pair(0, False, "a", "b"), scorer.Pair(0, True, "a", "c"),
             scorer.Pair(0, False, "a", "d")]  # fmt: skip

    distances = scorer.squared_distances(pairs, embeddings)

    np.testing.assert_allclose(distances, [0.0, 2.0, 2 - 2 * 0.6, 4.0])


def test_each_fold_is_scored_at_the_threshold_the_other_folds_choose(scorer: ModuleType) -> None:
    # Four pairs per fold: same-person pairs at distance 0.5 and others at 1.5, except one same-person pair of the
    # first fold at 1.2. The other folds still pick a threshold between 0.5 and 1.5, which misses that pair alone.
    folds = np.repeat(np.arange(10), 4)
    same = np.tile([True, True, False, False], 10)
    distances = np.where(same, 0.5, 1.5).astype(float)
    distances[0] = 1.2

    accuracy, thresholds = scorer.verification_accuracy(distances, same, folds)

    assert accuracy == pytest.approx(1 - (1 / 4) / 10)
    assert set(thresholds) == set(range(10))
    # The first threshold that separates the training pairs: just above 0.5, well below 1.5.
    assert all(0.5 < value < 1.5 for value in thresholds.values())


def test_a_pair_at_the_threshold_counts_as_different(scorer: ModuleType) -> None:
    # The sweep calls a pair the same below the threshold, so a same-person pair exactly at it is missed.
    folds = np.array([0, 0, 1, 1])
    same = np.array([True, False, True, False])

    accuracy, thresholds = scorer.verification_accuracy(np.array([0.0, 1.0, 0.0, 1.0]), same, folds)

    assert accuracy == 1.0 and thresholds == {0: 0.01, 1: 0.01}


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []
