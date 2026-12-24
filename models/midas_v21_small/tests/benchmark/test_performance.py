from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

GRID = (256, 256)


def _inverse_depth(frame: np.ndarray) -> list[np.ndarray]:
    """What the device returns for an RGB image, NCHW: a positive inverse depth that follows the image's pixels."""
    return [(1 + np.resize(frame.sum(axis=-1), (1, 1, *GRID))).astype(np.float32)]


def test_cli_saves_the_inverse_depth_of_an_image_over_the_default_capacity(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    runners = pyneat_runners(_inverse_depth)
    inference = load_script("inference")
    package = tmp_path / "midas_v21_small_w8a8"
    package.mkdir()
    (package / "midas_v21_small_w8a8_mpk.tar.gz").touch()
    # A 1080p photo, larger than the 720p frame the class sizes its buffers for by default.
    rgb = np.random.default_rng(0).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), rgb[:, :, ::-1])
    output = tmp_path / "out/depth.npy"

    assert inference.main(["--model-package-dir", str(package), "--input", str(image), "--output", str(output)]) == 0

    # Neat receives the RGB pixels untouched, and the file holds their inverse depth.
    np.testing.assert_array_equal(runners[0].inputs[0][0], rgb, strict=True)
    saved = np.load(output)
    np.testing.assert_array_equal(saved, _inverse_depth(rgb)[0].reshape(GRID), strict=True)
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
