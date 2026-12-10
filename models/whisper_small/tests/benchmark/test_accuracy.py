from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from model_registry.model_tests import measured_shortfalls


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_fleurs_recording(accuracy: dict[str, Any]) -> None:
    fleurs = accuracy["datasets"]["fleurs-en-us-test"]
    assert fleurs["evaluated_samples"] == fleurs["available_samples"]


def test_accuracy_scores_the_declared_sample_of_librispeech_that_fits_the_window(
    accuracy: dict[str, Any], model_dir: Path
) -> None:
    declared = yaml.safe_load((model_dir / "model.yaml").read_text(encoding="utf-8"))["accuracy"]["samples"]
    librispeech = accuracy["datasets"]["librispeech-test-other"]
    left_out = librispeech["details"]["longer_than_window"]
    assert librispeech["evaluated_samples"] == min(declared, librispeech["available_samples"]) - left_out
    assert librispeech["available_samples"] == 2939
    # The seeded sample of 2,000 holds 1 of test-other's 7 recordings longer than 30 s.
    assert left_out == 1
