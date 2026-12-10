from __future__ import annotations

import types
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def _superpoint_dataset(root: Path) -> Path:
    """A yfcc100m-keypoints val directory of three images at the 640 x 480 input's centre, one with 100 keypoints,
    and two listed pairs, one of them holding the short image."""
    rows = []
    for index, count in enumerate((512, 100, 512)):
        stem = root / "val" / "a" / str(index)
        stem.mkdir(parents=True)
        np.save(stem / "keypoints.npy", np.tile(np.array([320, 240], np.float32), (count, 1)))
        np.save(stem / "scores.npy", np.full(count, 0.5, np.float32))
        np.save(stem / "descriptors.npy", np.full((count, 256), 1 / 16, np.float32))
        rows.append(f"a/{index}.jpg 1280 960 0 {count}")
    (root / "annotations").mkdir()
    (root / "annotations" / "images.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "annotations" / "pairs_val.txt").write_text("a/0.jpg a/1.jpg 0 0\na/0.jpg a/2.jpg 0 0\n", encoding="utf-8")
    return root


def test_the_benchmark_pair_is_a_listed_pair_of_full_images(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    performance = load_script("performance")

    workload, images = performance.dataset_pair(_superpoint_dataset(tmp_path / "dataset"))
    tensors = performance.pair_tensors(images)

    # The pair holding the 100-keypoint image is never picked.
    assert workload == "the yfcc100m-keypoints-val pair a/0.jpg and a/2.jpg"
    assert [tensor.shape for tensor in tensors] == [(1, 1, 512, 2), (1, 1, 512, 1), (1, 1, 512, 256)] * 2
    # The keypoints sit at the input's centre, which SuperGlue's frame maps to the origin.
    assert all((tensor == 0).all() for tensor in tensors[0::3])


def test_the_model_takes_tensors_without_image_preprocessing(load_script: Callable[[str], ModuleType]) -> None:
    performance = load_script("performance")

    options = performance.tensor_options()

    assert options.preprocess.kind is performance.pyneat.InputKind.Tensor
    off = performance.pyneat.AutoFlag.Off
    assert (options.preprocess.resize.enable, options.preprocess.normalize.enable) == (off, off)
    assert options.preprocess.color_convert.enable is off


def test_one_core_benchmark_of_the_pair_gives_the_report(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    performance = load_script("performance")
    dataset = _superpoint_dataset(tmp_path / "dataset")
    monkeypatch.setattr(performance.pyneat.Tensor, "from_numpy", lambda array, **options: array)
    saved: list = []
    monkeypatch.setattr(performance.model_report, "from_performance", lambda benchmark, models, **options: (
        saved.append((benchmark, models, options)) or types.SimpleNamespace(save=saved.append)
    ))
    argv = ["script.py", "--mpk", "m.tar.gz", "--dataset", f"yfcc100m-keypoints-val={dataset}", "--output", "out"]
    monkeypatch.setattr("sys.argv", argv)

    performance.main()

    (benchmark, models, options), output = saved
    model = performance.pyneat.Model.return_value
    request = performance.pyneat.BenchmarkOptions.return_value
    model.benchmark.assert_called_once_with(request)
    assert (request.num_samples, request.min_duration_ms) == (1000, 60000)
    assert (request.include_mla_layer_stats, request.include_mla_stage_stats) == (True, True)
    _, images = performance.dataset_pair(dataset)
    for given, expected in zip(request.inputs, performance.pair_tensors(images), strict=True):
        np.testing.assert_array_equal(given, expected)
    assert (benchmark, models, output) == (model.benchmark.return_value, {"model": model}, "out")
    assert options["workload"].startswith("the yfcc100m-keypoints-val pair a/0.jpg and a/2.jpg")
    assert "Not timed: the CPU's Sinkhorn iterations and mutual-match extraction" in options["workload"]


def test_the_benchmark_normalizes_keypoints_as_accuracy_does(load_script: Callable[[str], ModuleType]) -> None:
    performance, accuracy = load_script("performance"), load_script("accuracy")
    keypoints = np.random.RandomState(7).uniform((0, 0), (640, 480), (512, 2))

    np.testing.assert_array_equal(
        performance.normalize_keypoints(keypoints, 640, 480), accuracy.normalize_keypoints(keypoints, 640, 480)
    )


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
