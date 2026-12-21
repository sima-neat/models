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


def _superpoint_dataset(root: Path) -> Path:
    """A yfcc100m-keypoints val directory of four images, the second with 100 keypoints, each with its own keypoints,
    scores and descriptors, and three listed pairs, one of them holding the short image."""
    rows = []
    for index, count in enumerate((512, 100, 512, 512)):
        stem = root / "val" / "a" / str(index)
        stem.mkdir(parents=True)
        np.save(stem / "keypoints.npy", np.tile(np.array([300 + index, 200 + index], np.float32), (count, 1)))
        np.save(stem / "scores.npy", np.full(count, index / 10, np.float16))
        np.save(stem / "descriptors.npy", np.full((count, 256), index / 16, np.float16))
        rows.append(f"a/{index}.jpg 1280 960 0 {count}")
    (root / "annotations").mkdir()
    (root / "annotations" / "images.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pairs = "a/0.jpg a/1.jpg 0 0\na/0.jpg a/2.jpg 0 0\na/2.jpg a/3.jpg 0 0\n"
    (root / "annotations" / "pairs_val.txt").write_text(pairs, encoding="utf-8")
    return root


def _image_inputs(calibration: ModuleType, root: Path, index: int) -> list[np.ndarray]:
    """One fixture image's keypoints, normalized as calibration.py does, its scores and its descriptors, in the MPK's
    channels-last shapes."""
    stem = root / "val" / "a" / str(index)
    keypoints = calibration.normalized(np.load(stem / "keypoints.npy"))
    scores, descriptors = np.load(stem / "scores.npy"), np.load(stem / "descriptors.npy")
    return [keypoints.reshape(1, 1, 512, 2), scores.reshape(1, 1, 512, 1), descriptors.reshape(1, 1, 512, 256)]


def _arguments(tmp_path: Path) -> list[str]:
    mpk = tmp_path / "m.tar.gz"
    mpk.touch()
    root = _superpoint_dataset(tmp_path / "dataset")
    return ["--mpk", str(mpk), "--dataset", f"yfcc100m-keypoints-val={root}", "--output", "out"]


def test_core_times_the_seeded_usable_pair_after_the_runner_closes(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("cv2")
    monkeypatch.setitem(sys.modules, "models.superpoint.scripts.inference", None)
    performance = load_script("performance")
    calibration = load_script("calibration")
    args = _arguments(tmp_path)
    root = tmp_path / "dataset"
    # Seed 0 picks the second full pair, skipping the pair with the 100-keypoint image.
    expected = _image_inputs(calibration, root, 2) + _image_inputs(calibration, root, 3)
    model = sys.modules["pyneat"].Model.return_value
    runner = model.build.return_value
    runner.run.return_value = [SimpleNamespace(to_numpy=lambda copy: np.zeros((1, 513, 513), np.float32))]
    sys.modules["pyneat"].Tensor.from_numpy.side_effect = lambda array, **options: array
    from_performance = MagicMock()
    monkeypatch.setattr(performance.model_report, "from_performance", from_performance)

    def benchmark(options):
        # One prediction checked the pair, and its runner is closed while the package is still there.
        runner.run.assert_called_once()
        runner.close.assert_called_once()
        assert Path(sys.modules["pyneat"].Model.call_args.args[0]).is_file()
        for tensors in (runner.run.call_args.args[0], options.inputs):
            for given, wanted in zip(tensors, expected, strict=True):
                # The stored values are float16.
                assert given.dtype == np.float32
                np.testing.assert_array_equal(given, wanted)
        assert (options.num_samples, options.min_duration_ms) == (1_000, 60_000)
        assert options.include_mla_layer_stats is options.include_mla_stage_stats is True
        return "core report"

    model.benchmark.side_effect = benchmark

    performance.main(args)

    assert from_performance.call_args.args == ("core report", {"model": model})
    timed, not_timed = from_performance.call_args.kwargs["workload"].split("Not timed: ")
    assert timed.startswith("yfcc100m-keypoints-val pair a/2.jpg and a/3.jpg")
    assert "Sinkhorn iterations" in not_timed and "mutual-match extraction" in not_timed
    from_performance.return_value.save.assert_called_once_with(Path("out"))


def test_failed_prediction_stops_before_timing(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    performance = load_script("performance")
    args = _arguments(tmp_path)
    model = sys.modules["pyneat"].Model.return_value
    runner = model.build.return_value
    runner.run.side_effect = TimeoutError("matcher timeout")

    with pytest.raises(TimeoutError, match="matcher timeout"):
        performance.main(args)

    model.benchmark.assert_not_called()
    runner.close.assert_called_once()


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
