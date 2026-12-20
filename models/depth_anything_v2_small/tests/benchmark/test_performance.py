from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

GRID = (518, 686)


def _inverse_depth(tensor: np.ndarray) -> list[np.ndarray]:
    """What the device returns for a prepared image, NCHW: a positive inverse depth that follows every input pixel."""
    return [(1 + np.abs(tensor).sum(axis=-1)).astype(np.float32).reshape(1, 1, *GRID)]


def test_cli_saves_the_inverse_depth_of_the_calibration_input(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    runners = pyneat_runners(_inverse_depth)
    inference, calibration = load_script("inference"), load_script("calibration")
    package = tmp_path / "depth_anything_v2_small_w8a16"
    package.mkdir()
    (package / "depth_anything_v2_small_w8a16_mpk.tar.gz").touch()
    # A frame neither 686x518 nor its aspect ratio, so the resize must stretch it.
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), np.random.default_rng(0).integers(0, 256, (480, 600, 3), dtype=np.uint8))
    output = tmp_path / "out/depth.npy"

    assert inference.main(["--model-package-dir", str(package), "--input", str(image), "--output", str(output)]) == 0

    # The device receives the calibration and accuracy input bit for bit, and the file holds its inverse depth.
    expected = calibration.preprocess_image(image.read_bytes())
    np.testing.assert_array_equal(runners[0].inputs[0][0], expected, strict=True)
    saved = np.load(output)
    np.testing.assert_array_equal(saved, _inverse_depth(expected)[0].reshape(GRID), strict=True)
    assert capsys.readouterr().out == f"{output}: relative inverse depth {saved.min():.3f} to {saved.max():.3f}\n"


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_the_execution_plan_the_browser_draws(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    plan = component["execution_plan"]
    assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
    assert plan["nodes"] and plan["edges"]


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    layer_stats, stage_stats = component["mla_layer_stats"], component["mla_stage_stats"]
    assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok")
    assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), "Core returned no MLA layer latency"
    assert stage_stats["stages"], "Core returned no MLA stage latency"
