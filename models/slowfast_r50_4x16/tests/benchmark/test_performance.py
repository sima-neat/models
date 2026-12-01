from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


@pytest.fixture
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    pytest.importorskip("cv2")
    return load_script("performance")


def test_the_benchmark_video_is_a_seeded_validation_video(tmp_path: Path, script: ModuleType) -> None:
    names = ["c.mp4", "a.mp4", "b.mp4"]
    (tmp_path / "val").mkdir()
    for name in [*names, "._a.mp4"]:
        (tmp_path / "val" / name).write_bytes(b"")

    video = script.sample_video(tmp_path)

    # The "._a.mp4" companion macOS tar writes is not a video, so the choice is among the three.
    assert video == tmp_path / "val" / random.Random(0).choice(sorted(names))
    with pytest.raises(SystemExit, match="not an extracted dataset directory"):
        script.sample_video(tmp_path / "missing")


def test_the_model_takes_clips_without_image_preprocessing(script: ModuleType) -> None:
    options = script.tensor_options()

    assert options.preprocess.kind is script.pyneat.InputKind.Tensor
    off = script.pyneat.AutoFlag.Off
    assert (options.preprocess.resize.enable, options.preprocess.normalize.enable) == (off, off)
    assert options.preprocess.color_convert.enable is off


def test_the_benchmark_passes_the_stacked_slow_then_fast_frames(
    monkeypatch: pytest.MonkeyPatch, script: ModuleType
) -> None:
    clip = np.arange(32, dtype=np.float32).reshape(32, 1, 1, 1)
    monkeypatch.setattr(script, "read_clip", lambda video: clip)

    script.clip_tensors(Path("val/a.mp4"))

    calls = script.pyneat.Tensor.from_numpy.call_args_list
    assert [call.args[0].shape for call in calls] == [(1, 4, 1, 1), (1, 32, 1, 1)]
    assert calls[0].args[0].ravel().tolist() == [0, 10, 20, 31]
    assert {call.kwargs["layout"] for call in calls} == {script.pyneat.TensorLayout.HWC}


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
