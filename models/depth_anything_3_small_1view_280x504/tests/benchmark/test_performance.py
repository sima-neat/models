from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

GRID = (280, 504)


def _depth_and_confidence(tensor: np.ndarray) -> list[np.ndarray]:
    """What the device returns for a prepared image, NCHW: a depth that follows every input pixel, and a confidence."""
    depth = (1 + np.abs(tensor).sum(axis=-1)).astype(np.float32)
    return [depth.reshape(1, 1, *GRID), np.full((1, 1, *GRID), 5.0, np.float32)]


def test_cli_saves_both_maps_of_accuracys_published_input(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    runners = pyneat_runners(_depth_and_confidence)
    inference, preprocess = load_script("inference"), load_script("preprocess")
    package = tmp_path / "depth_anything_3_small_1view_280x504_w8a16"
    package.mkdir()
    (package / "depth_anything_3_small_1view_280x504_w8a16_mpk.tar.gz").touch()
    # A 640x480 frame, wider in aspect than the grid, so the cover resize crops it.
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8))
    output = tmp_path / "out/depth.npz"

    assert inference.main(["--model-package-dir", str(package), "--input", str(image), "--output", str(output)]) == 0

    # The device receives accuracy's published input bit for bit, and the file holds both of its maps.
    expected = preprocess.preprocess_image(image.read_bytes())
    np.testing.assert_array_equal(runners[0].inputs[0][0], expected, strict=True)
    depth, confidence = (array.reshape(GRID) for array in _depth_and_confidence(expected))
    with np.load(output) as saved:
        assert sorted(saved) == ["confidence", "depth"]
        np.testing.assert_array_equal(saved["depth"], depth, strict=True)
        np.testing.assert_array_equal(saved["confidence"], confidence, strict=True)
    assert capsys.readouterr().out == f"{output}: relative depth {depth.min():.3f} to {depth.max():.3f}\n"


def test_performance_meets_expected_values(performance: dict[str, Any], model_dir: Path, build_profile: str) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_includes_execution_plan_and_mla_stats(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    plan = component["execution_plan"]
    assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
    assert plan["nodes"] and plan["edges"]
    assert component["mla_layer_stats"]["status"] == "ok"
    assert component["mla_stage_stats"]["status"] == "ok"
