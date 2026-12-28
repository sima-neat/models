from __future__ import annotations

from pathlib import Path
from typing import Any

from model_registry.model_tests import measured_shortfalls


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_transcribes_faster_than_real_time(performance: dict[str, Any]) -> None:
    assert performance["metrics"]["rtfx"] > 1


def test_performance_measures_clips_that_fill_the_30_s_window(performance: dict[str, Any]) -> None:
    # One recording per request would time mostly the padding of Whisper's fixed window.
    assert "as fit in Whisper's 30 s window" in performance["workload"]
