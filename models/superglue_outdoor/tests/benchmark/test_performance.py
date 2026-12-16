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
    """A yfcc100m-keypoints val directory of four images, the second with 100 keypoints, each with its own keypoints,
    scores and descriptors, and three listed pairs, one of them holding the short image."""
    rows = []
    for index, count in enumerate((512, 100, 512, 512)):
        stem = root / "val" / "a" / str(index)
        stem.mkdir(parents=True)
        np.save(stem / "keypoints.npy", np.tile(np.array([300 + index, 200 + index], np.float32), (count, 1)))
        np.save(stem / "scores.npy", np.full(count, index / 10, np.float32))
        np.save(stem / "descriptors.npy", np.full((count, 256), index / 16, np.float32))
        rows.append(f"a/{index}.jpg 1280 960 0 {count}")
    (root / "annotations").mkdir()
    (root / "annotations" / "images.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pairs = "a/0.jpg a/1.jpg 0 0\na/0.jpg a/2.jpg 0 0\na/2.jpg a/3.jpg 0 0\n"
    (root / "annotations" / "pairs_val.txt").write_text(pairs, encoding="utf-8")
    return root


def _image_inputs(performance: ModuleType, root: Path, index: int) -> list[np.ndarray]:
    """One fixture image's keypoints, normalized as calibration.py does, its scores and its descriptors, in the MPK's
    channels-last shapes."""
    stem = root / "val" / "a" / str(index)
    keypoints = performance.normalized(np.load(stem / "keypoints.npy"))
    scores, descriptors = np.load(stem / "scores.npy"), np.load(stem / "descriptors.npy")
    return [keypoints.reshape(1, 1, 512, 2), scores.reshape(1, 1, 512, 1), descriptors.reshape(1, 1, 512, 256)]


def test_the_benchmark_pair_is_the_seeded_listed_pair_of_full_images(
    tmp_path: Path, load_script: Callable[[str], ModuleType]
) -> None:
    performance = load_script("performance")
    root = _superpoint_dataset(tmp_path / "dataset")
    expected = _image_inputs(performance, root, 2) + _image_inputs(performance, root, 3)

    names, inputs = performance.dataset_pair(root)

    # random.Random(0) picks the second of the two full pairs; the pair holding the 100-keypoint image is left out.
    assert names == ("a/2.jpg", "a/3.jpg")
    assert [value.shape for value in inputs] == [(1, 1, 512, 2), (1, 1, 512, 1), (1, 1, 512, 256)] * 2
    for value, wanted in zip(inputs, expected, strict=True):
        np.testing.assert_array_equal(value, wanted)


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
    root = _superpoint_dataset(tmp_path / "dataset")
    expected = _image_inputs(performance, root, 2) + _image_inputs(performance, root, 3)
    monkeypatch.setattr(performance.pyneat.Tensor, "from_numpy", lambda array, **options: array)
    saved: list = []
    monkeypatch.setattr(performance.model_report, "from_performance", lambda benchmark, models, **options: (
        saved.append((benchmark, models, options)) or types.SimpleNamespace(save=saved.append)
    ))
    argv = ["script.py", "--mpk", "m.tar.gz", "--dataset", f"yfcc100m-keypoints-val={root}", "--output", "out"]
    monkeypatch.setattr("sys.argv", argv)

    performance.main()

    (benchmark, models, options), output = saved
    model = performance.pyneat.Model.return_value
    (mpk, model_options), _ = performance.pyneat.Model.call_args
    assert mpk == "m.tar.gz"
    assert model_options.preprocess.kind is performance.pyneat.InputKind.Tensor
    request = performance.pyneat.BenchmarkOptions.return_value
    model.benchmark.assert_called_once_with(request)
    assert (request.num_samples, request.min_duration_ms) == (1000, 60000)
    assert (request.include_mla_layer_stats, request.include_mla_stage_stats) == (True, True)
    for given, wanted in zip(request.inputs, expected, strict=True):
        np.testing.assert_array_equal(given, wanted)
    assert (benchmark, models, output) == (model.benchmark.return_value, {"model": model}, "out")
    assert options["workload"].startswith("the yfcc100m-keypoints-val pair a/2.jpg and a/3.jpg")
    assert "the Model only, on the tensor route" in options["workload"]
    assert "Not timed: the CPU's 20 Sinkhorn iterations and mutual-match extraction" in options["workload"]


def test_another_dataset_is_refused(
    tmp_path: Path, load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    performance = load_script("performance")
    monkeypatch.setattr("sys.argv", ["script.py", "--mpk", "m", "--dataset", f"other={tmp_path}", "--output", "out"])

    with pytest.raises(SystemExit, match="--dataset must be yfcc100m-keypoints-val"):
        performance.main()
    performance.pyneat.Model.assert_not_called()


def test_the_benchmark_normalizes_keypoints_as_accuracy_does(load_script: Callable[[str], ModuleType]) -> None:
    performance, accuracy = load_script("performance"), load_script("accuracy")
    keypoints = np.random.RandomState(7).uniform((0, 0), (640, 480), (512, 2))

    np.testing.assert_array_equal(performance.normalized(keypoints), accuracy.normalize_keypoints(keypoints, 640, 480))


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
