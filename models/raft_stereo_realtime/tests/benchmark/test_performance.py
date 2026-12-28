from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

GRID = (540, 960)


def _disparity(frame: np.ndarray) -> list[np.ndarray]:
    """What the device returns, NHWC: a disparity that follows both halves of the frame."""
    half = frame.shape[1] // 2
    shift = float(np.abs(frame[:, :half].astype(np.float32) - frame[:, half:]).mean())
    return [np.full((1, *GRID, 1), shift, np.float32)]


def test_cli_saves_the_disparity_of_the_side_by_side_rgb_frame(
    load_script: Callable[[str], ModuleType],
    pyneat_runners: Callable,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cv2 = pytest.importorskip("cv2")
    runners = pyneat_runners(_disparity)
    pyneat = sys.modules["pyneat"]
    inference = load_script("inference")
    package = tmp_path / "raft_stereo_realtime_w16a16"
    package.mkdir()
    (package / "raft_stereo_realtime_w16a16_mpk.tar.gz").touch()
    rng = np.random.default_rng(0)
    left, right = (rng.integers(0, 256, (300, 400, 3), dtype=np.uint8) for _ in range(2))
    views = [tmp_path / "left.png", tmp_path / "right.png"]
    for path, view in zip(views, (left, right)):
        assert cv2.imwrite(str(path), view[:, :, ::-1])
    output = tmp_path / "out/disparity.npy"

    inputs = ["--input", *map(str, views)]
    assert inference.main(["--model-package-dir", str(package), *inputs, "--output", str(output)]) == 0

    # The views reach Neat as one RGB frame, the left one first, which Neat stretches and ImageNet-normalizes.
    frame = np.concatenate([left, right], axis=1)
    np.testing.assert_array_equal(runners[0].inputs[0][0], frame, strict=True)
    preprocess = pyneat.Model.call_args.args[1].preprocess
    assert (preprocess.resize.mode, preprocess.preset) == (pyneat.ResizeMode.Stretch, pyneat.NormalizePreset.ImageNet)
    disparity = _disparity(frame)[0].reshape(GRID)
    np.testing.assert_array_equal(np.load(output), disparity, strict=True)
    assert capsys.readouterr().out == f"{output}: median disparity {disparity[0, 0]:.2f} px on the 960x540 grid\n"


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
    assert frame["shape"] == [1, 720, 2560, 3]


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    layer_stats, stage_stats = component["mla_layer_stats"], component["mla_stage_stats"]
    assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok")
    assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), "Core returned no MLA layer latency"
    assert stage_stats["stages"], "Core returned no MLA stage latency"
