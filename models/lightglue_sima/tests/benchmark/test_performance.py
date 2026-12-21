from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

# Ground truth for a pairs line: two identity intrinsics and an identity pose.
IDENTITY = " ".join(["1 0 0 0 1 0 0 0 1"] * 2 + ["1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"])


def _image(index: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixture image index's 512 keypoints and descriptors, distinct from every other image's."""
    keypoints = np.tile(np.array([300 + index, 200 + index], np.float32), (512, 1))
    return keypoints, np.full((512, 256), index / 16, np.float32)


def _write_val(root: Path, counts: dict[int, int]) -> None:
    """A yfcc100m-superpoint-open val directory: images s/<index>.jpg with this many keypoints, each image's keypoints
    and descriptors, and pairs of consecutive images."""
    names = [f"s/{index}.jpg" for index in counts]
    for index, name in zip(counts, names):
        directory = root / "val" / Path(name).with_suffix("")
        directory.mkdir(parents=True)
        keypoints, descriptors = _image(index)
        np.save(directory / "keypoints.npy", keypoints[: counts[index]])
        np.save(directory / "descriptors.npy", descriptors[: counts[index]])
    (root / "annotations").mkdir()
    rows = [f"{name} 1280 960 0 {count}" for name, count in zip(names, counts.values())]
    (root / "annotations" / "images.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pairs = [f"{first} {second} 0 0 {IDENTITY}" for first, second in zip(names, names[1:])]
    (root / "annotations" / "pairs_val.txt").write_text("\n".join(pairs) + "\n", encoding="utf-8")


# Four full images and a fifth with 300 keypoints, so the last pair is not usable.
COUNTS = {0: 512, 1: 512, 2: 512, 3: 512, 4: 300}


@pytest.fixture
def script(load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """performance.py, with each Neat tensor standing for its array."""
    monkeypatch.setitem(sys.modules, "models.superpoint_open.scripts.inference", None)
    monkeypatch.setitem(sys.modules, "cv2", None)
    script = load_script("performance")
    monkeypatch.setattr(sys.modules["pyneat"].Tensor, "from_numpy", lambda array, **options: array)
    return script


def _arguments(tmp_path: Path, dataset: str) -> list[str]:
    mpk = tmp_path / "m.tar.gz"
    mpk.touch()
    return ["--mpk", str(mpk), "--dataset", f"{dataset}={tmp_path}", "--output", "out"]


def test_whole_predictions_are_timed_on_the_seeded_usable_pair(
    tmp_path: Path, script: ModuleType, monkeypatch: pytest.MonkeyPatch, load_script
) -> None:
    _write_val(tmp_path / "yfcc100m-superpoint-open-val", COUNTS)
    arguments = _arguments(tmp_path, "yfcc100m-superpoint-open-val")
    # Seed 0 picks pair 1, 2 among the three usable pairs. Image 4 has only 300 points.
    expected = load_script("calibration").matcher_inputs(_image(1), _image(2))
    model = sys.modules["pyneat"].Model.return_value
    runner = model.build.return_value
    runner.run.return_value = [SimpleNamespace(to_numpy=lambda copy: np.zeros((512, 512), np.float32))]
    report = MagicMock()

    def benchmark_pipeline(predict, timed_model, *, close, workload, inputs):
        # One prediction runs first, on the runner the timed predictions keep using.
        runner.run.assert_called_once()
        runner.close.assert_not_called()

        matches = predict()

        assert matches.indices.shape == (0, 2) and runner.run.call_count == 2
        model.build.assert_called_once()
        for tensors in (*(call.args[0] for call in runner.run.call_args_list), inputs):
            for given, wanted in zip(tensors, expected.values(), strict=True):
                np.testing.assert_array_equal(given, wanted)

        assert timed_model is model
        assert workload.startswith("yfcc100m-superpoint-open-val pair s/1.jpg and s/2.jpg")
        assert "Not timed: SuperPoint Open, whose stored" in workload
        close()
        runner.close.assert_called_once()
        return report

    monkeypatch.setattr(script, "benchmark_pipeline", benchmark_pipeline)

    script.main(arguments)

    report.save.assert_called_once_with(Path("out"))


def test_failed_prediction_stops_before_timing(
    tmp_path: Path, script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_val(tmp_path, COUNTS)
    arguments = _arguments(tmp_path, "yfcc100m-superpoint-open-val")
    model = sys.modules["pyneat"].Model.return_value
    runner = model.build.return_value
    runner.run.side_effect = TimeoutError("matcher timeout")

    monkeypatch.setattr(script, "benchmark_pipeline", MagicMock())

    with pytest.raises(TimeoutError, match="matcher timeout"):
        script.main(arguments)

    script.benchmark_pipeline.assert_not_called()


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
