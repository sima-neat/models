from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_performance_measures_a_seeded_image_from_the_pittsburgh_folders(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "pyneat", MagicMock())
    performance = load_script("performance")
    import model_inputs.frame as frame_inputs

    monkeypatch.setattr(frame_inputs, "read_rgb", lambda path: np.zeros((480, 640, 3), np.uint8))
    image_dir = tmp_path / "images/000"
    image_dir.mkdir(parents=True)
    for index in range(3):
        (image_dir / f"{index:06d}_pitch1_yaw1.jpg").touch()

    image, frame = performance.load_frame(tmp_path, performance.IMAGES, pattern=performance.IMAGE_PATTERN)

    # A fixed seed, not the first file, picks the image every build measures.
    assert image.relative_to(tmp_path).as_posix() == "images/000/000001_pitch1_yaw1.jpg"
    assert frame.shape == (720, 1280, 3)


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_the_execution_plan_the_browser_draws(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    plan = component["execution_plan"]
    assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
    assert plan["nodes"] and plan["edges"]


def test_execution_plan_takes_the_benchmark_frame(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    (frame,) = component["execution_plan"]["edges"][0]["tensors"]
    assert frame["shape"] == [1, 720, 1280, 3]


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    layer_stats, stage_stats = component["mla_layer_stats"], component["mla_stage_stats"]
    assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok")
    assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), "Core returned no MLA layer latency"
    assert stage_stats["stages"], "Core returned no MLA stage latency"
