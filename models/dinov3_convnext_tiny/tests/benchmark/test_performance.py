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


def test_performance_load_inputs_draws_one_seeded_rgb_image(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "pyneat", MagicMock())
    performance = load_script("performance")
    split = tmp_path / "val2012"
    split.mkdir()
    for index in range(1, 4):
        # A solid color whose red differs per image; OpenCV writes channels in BGR order.
        bgr = np.full((4, 6, 3), (10, 120, 40 * index), np.uint8)
        assert cv2.imwrite(str(split / f"ILSVRC2012_val_{index:08d}.JPEG"), bgr)

    path, image = performance.load_inputs(tmp_path)
    assert path.name == "ILSVRC2012_val_00000002.JPEG"
    assert (image.shape, image.dtype) == ((4, 6, 3), np.uint8)
    assert np.allclose(image[0, 0], (80, 120, 10), atol=3)


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_the_execution_plan_the_browser_draws(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    plan = component["execution_plan"]
    assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
    assert plan["nodes"] and plan["edges"]


def test_execution_plan_takes_the_prepared_image(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    plan = component["execution_plan"]
    (source,) = [node["id"] for node in plan["nodes"] if node["kind"] == "Input"]
    (image,) = [tensor for edge in plan["edges"] if edge["from"] == source for tensor in edge["tensors"]]
    assert image["shape"] == [1, 224, 224, 3]


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    layer_stats, stage_stats = component["mla_layer_stats"], component["mla_stage_stats"]
    assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok")
    assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), "Core returned no MLA layer latency"
    assert stage_stats["stages"], "Core returned no MLA stage latency"
