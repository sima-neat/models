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


def test_execution_plan_takes_the_full_size_grayscale_frame(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    (frame,) = component["execution_plan"]["edges"][0]["tensors"]
    assert [size for size in frame["shape"] if size != 1] == [720, 1280]


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    (component,) = performance["components"].values()
    layer_stats, stage_stats = component["mla_layer_stats"], component["mla_stage_stats"]
    assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok")
    assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), "Core returned no MLA layer latency"
    assert stage_stats["stages"], "Core returned no MLA stage latency"


def test_core_times_the_checked_frame_after_the_runner_closes(load_script, tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "pyneat", MagicMock())
    script = load_script("performance")
    mpk = tmp_path / "selected.tar.gz"
    mpk.touch()
    image = tmp_path / "val" / "v_scene" / "1.ppm"
    image.parent.mkdir(parents=True)
    assert cv2.imwrite(str(image), np.full((24, 32, 3), [255, 100, 5], np.uint8))
    extractor = MagicMock()
    extractor.__enter__.return_value = extractor
    model_class = MagicMock(return_value=extractor)
    monkeypatch.setattr(script, "SuperpointOpen", model_class)
    from_performance = MagicMock()
    monkeypatch.setattr(script.model_report, "from_performance", from_performance)

    def benchmark(options):
        extractor.infer.assert_called_once()
        extractor.__exit__.assert_called_once()
        assert model_class.call_args.args[0].is_dir()
        (checked,) = extractor.infer.call_args.args
        assert checked.shape == (720, 1280, 3)
        assert extractor.frame_tensor.call_args.args[0] is checked
        assert options.inputs == [extractor.frame_tensor.return_value]
        assert (options.num_samples, options.min_duration_ms) == (1_000, 60_000)
        assert options.include_mla_layer_stats is options.include_mla_stage_stats is True
        return "core report"

    extractor.model.benchmark.side_effect = benchmark

    script.main(["--mpk", str(mpk), "--dataset", f"hpatches-val={tmp_path}", "--output", str(tmp_path)])

    assert from_performance.call_args.args == ("core report", {"model": extractor.model})
    timed, not_timed = from_performance.call_args.kwargs["workload"].split("Not timed: ")
    assert "v_scene/1.ppm" in timed and "SuperPoint decoder" in timed
    assert "grayscale conversion" in not_timed
    from_performance.return_value.save.assert_called_once_with(tmp_path)
