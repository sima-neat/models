from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from model_registry.model_tests import measured_shortfalls


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


@pytest.mark.parametrize(("name", "available"), [("fleurs-en-us-test", 647), ("fleurs-ja-jp-test", 650)])
def test_accuracy_scores_the_declared_sample_of_fleurs(
    accuracy: dict[str, Any], declared_sample_scored, name: str, available: int
) -> None:
    declared_sample_scored(accuracy, name, available=available)


def test_accuracy_scores_japanese_by_character_error_rate_alone(accuracy: dict[str, Any]) -> None:
    assert set(accuracy["datasets"]["fleurs-ja-jp-test"]["metrics"]) == {"cer"}


def test_accuracy_scores_the_declared_sample_of_librispeech_that_fits_the_window(
    accuracy: dict[str, Any], declared_sample_scored
) -> None:
    left_out = accuracy["datasets"]["librispeech-val"]["details"]["longer_than_window"]
    declared_sample_scored(accuracy, "librispeech-val", available=2939, left_out=left_out)
    # The seeded sample of 500 holds none of test-other's 7 recordings longer than 30 s.
    assert left_out == 0
