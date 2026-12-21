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


def test_performance_times_whole_predictions_on_the_frame_it_checked(load_script, tmp_path, monkeypatch):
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
    monkeypatch.setattr(script, "SuperpointOpen", MagicMock(return_value=extractor))
    report = MagicMock()

    def benchmark_pipeline(predict, model, *, close, workload, inputs):
        ((checked,), _) = extractor.infer.call_args
        assert checked.shape == (720, 1280, 3)
        extractor.__exit__.assert_not_called()

        assert predict() is extractor.infer.return_value

        assert extractor.infer.call_count == 2 and extractor.infer.call_args.args[0] is checked
        assert (model, close) == (extractor.model, extractor.close)
        assert inputs == [extractor.frame_tensor.return_value]
        assert "v_scene/1.ppm" in workload
        assert workload.endswith("Not timed: CPU image decoding and 720p letterboxing.")
        return report

    monkeypatch.setattr(script, "benchmark_pipeline", benchmark_pipeline)

    script.main(["--mpk", str(mpk), "--dataset", f"hpatches-val={tmp_path}", "--output", str(tmp_path)])

    report.save.assert_called_once_with(tmp_path)
