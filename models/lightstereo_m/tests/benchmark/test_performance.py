from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

VIEW = (540, 960)


def _disparity(frame: np.ndarray) -> list[np.ndarray]:
    """What the device returns, NHWC: a disparity that follows both halves of the frame."""
    left, right = frame[:, : VIEW[1]], frame[:, VIEW[1] :]
    return [(np.abs(left - right).sum(axis=-1) + 1).astype(np.float32).reshape(1, *VIEW, 1)]


def test_cli_saves_the_disparity_of_the_fp32_baselines_side_by_side_frame(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    runners = pyneat_runners(_disparity)
    inference, scene_flow = load_script("inference"), load_script("scene_flow")
    package = tmp_path / "lightstereo_m_w16a16"
    package.mkdir()
    (package / "lightstereo_m_w16a16_mpk.tar.gz").touch()
    rng = np.random.default_rng(0)
    views = [tmp_path / "left.png", tmp_path / "right.png"]
    for path in views:
        assert cv2.imwrite(str(path), rng.integers(0, 256, (*VIEW, 3), dtype=np.uint8))
    output = tmp_path / "out/disparity.npy"

    inputs = ["--input", *map(str, views)]
    assert inference.main(["--model-package-dir", str(package), *inputs, "--output", str(output)]) == 0

    # The left view fills the first 960 columns and the right view the rest, bit for bit as the calibration and the
    # FP32 baseline prepare them, and the file holds the left view's disparity.
    expected = np.concatenate([scene_flow.preprocess_image(path.read_bytes()) for path in views], axis=1)
    np.testing.assert_array_equal(runners[0].inputs[0][0], expected, strict=True)
    disparity = _disparity(expected)[0].reshape(VIEW)
    np.testing.assert_array_equal(np.load(output), disparity, strict=True)
    assert capsys.readouterr().out == f"{output}: median disparity {np.median(disparity):.2f} px\n"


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
