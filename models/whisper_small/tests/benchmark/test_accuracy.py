from __future__ import annotations

from pathlib import Path
from typing import Any

from model_registry.model_tests import measured_shortfalls


def test_accuracy_meets_its_expected_values(accuracy: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "accuracy", build_profile, accuracy) == []


def test_accuracy_scores_every_fleurs_recording(accuracy: dict[str, Any]) -> None:
    fleurs = accuracy["datasets"]["fleurs-ja-jp-test"]
    assert fleurs["evaluated_samples"] == fleurs["available_samples"]


def test_accuracy_scores_japanese_by_character_error_rate_alone(accuracy: dict[str, Any]) -> None:
    assert set(accuracy["datasets"]["fleurs-ja-jp-test"]["metrics"]) == {"cer"}
