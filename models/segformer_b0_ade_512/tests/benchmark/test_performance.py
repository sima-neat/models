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


def test_performance_measures_a_seeded_ade20k_image(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "pyneat", MagicMock())
    performance = load_script("performance")
    helpers = load_script("utils.performance_helpers")
    image_dir = tmp_path / "ade20k-val/images/validation"
    image_dir.mkdir(parents=True)
    for index in range(1, 12):
        assert cv2.imwrite(str(image_dir / f"ADE_val_{index:08d}.jpg"), np.full((480, 640, 3), index * 10, np.uint8))

    image, frame = helpers.load_inputs(tmp_path, performance.DATASET, performance.IMAGES)

    # A fixed seed, not the first file, picks the image every build measures.
    assert image.name == "ADE_val_00000007.jpg"
    assert frame.shape == (720, 1280, 3) and frame[360, 640, 0] == 70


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
