from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_the_execution_plan_the_browser_draws(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    plan = component["execution_plan"]
    assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
    assert plan["nodes"] and plan["edges"]


def test_execution_plan_takes_the_prepared_grayscale_tensor(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    (frame,) = component["execution_plan"]["edges"][0]["tensors"]
    assert frame["shape"] == [1, 480, 640, 1]
    assert frame["dtype"] == "float32"


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    layer_stats, stage_stats = component["mla_layer_stats"], component["mla_stage_stats"]
    assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok")
    assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), "Core returned no MLA layer latency"
    assert stage_stats["stages"], "Core returned no MLA stage latency"


def test_performance_checks_the_same_grayscale_input_before_timing(load_script, tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    pyneat = MagicMock()
    monkeypatch.setitem(sys.modules, "pyneat", pyneat)
    script = load_script("performance")
    mpk = tmp_path / "selected.tar.gz"
    mpk.touch()
    image = tmp_path / "val" / "v_scene" / "1.ppm"
    image.parent.mkdir(parents=True)
    assert cv2.imwrite(str(image), np.full((24, 32, 3), [255, 100, 5], np.uint8))
    model = pyneat.Model.return_value
    runner = model.build.return_value
    decoded = MagicMock()
    decoded.keypoints.to_numpy.return_value = np.empty((0, 2), np.float32)
    decoded.scores.to_numpy.return_value = np.empty(0, np.float32)
    decoded.descriptors.to_numpy.return_value = np.empty((0, 256), np.float32)
    pyneat.decode_superpoint.return_value = [decoded]
    pyneat.Tensor.from_numpy.side_effect = lambda array, *, copy: np.array(array, copy=copy)
    report = MagicMock()
    monkeypatch.setattr(script.model_report, "from_performance", report)

    def check_inputs(options):
        # One prediction runs first, and the benchmark times the same prepared grayscale tensor.
        runner.run.assert_called_once()
        (checked,) = runner.run.call_args.args[0]
        (timed,) = options.inputs
        np.testing.assert_array_equal(checked, timed, strict=True)
        assert timed.shape == (480, 640, 1) and timed.dtype == np.float32

    model.benchmark.side_effect = check_inputs

    script.main(["--mpk", str(mpk), "--dataset", f"hpatches-val={tmp_path}", "--output", str(tmp_path)])

    model.benchmark.assert_called_once()
    workload = report.call_args.kwargs["workload"]
    assert "v_scene/1.ppm" in workload and "weighted RGB to grayscale" in workload.split("Not timed:")[1]
