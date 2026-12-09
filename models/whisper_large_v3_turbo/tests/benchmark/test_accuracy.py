from __future__ import annotations

from pathlib import Path
from typing import Any

from model_registry.model_tests import measured_shortfalls


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_fleurs_recording(accuracy: dict[str, Any]) -> None:
    fleurs = accuracy["datasets"]["fleurs-en-us-test"]
    assert fleurs["evaluated_samples"] == fleurs["available_samples"]


def test_accuracy_scores_every_librispeech_recording_that_fits_the_window(accuracy: dict[str, Any]) -> None:
    librispeech = accuracy["datasets"]["librispeech-test-other"]
    left_out = librispeech["details"]["longer_than_window"]
    assert librispeech["evaluated_samples"] == librispeech["available_samples"] - left_out
    # test-other holds 7 recordings longer than 30 s.
    assert left_out == 7
