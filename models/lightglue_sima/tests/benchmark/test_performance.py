from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls

# Ground truth for a pairs line: two identity intrinsics and an identity pose.
IDENTITY = " ".join(["1 0 0 0 1 0 0 0 1"] * 2 + ["1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"])


def _write_val(root: Path, counts: dict[str, int]) -> None:
    """A yfcc100m-superpoint-open val directory: each image's keypoints and descriptors, and consecutive image pairs."""
    names = sorted(counts)
    for name in names:
        directory = root / "val" / Path(name).with_suffix("")
        directory.mkdir(parents=True)
        np.save(directory / "keypoints.npy", np.zeros((counts[name], 2), np.float32))
        np.save(directory / "descriptors.npy", np.zeros((counts[name], 256), np.float32))
    (root / "annotations").mkdir()
    rows = [f"{name} 1280 960 0 {counts[name]}" for name in names]
    (root / "annotations" / "images.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    pairs = [f"{first} {second} 0 0 {IDENTITY}" for first, second in zip(names, names[1:])]
    (root / "annotations" / "pairs_val.txt").write_text("\n".join(pairs) + "\n", encoding="utf-8")


@pytest.fixture
def script(load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """script.py, with each Neat tensor standing for its array and options."""
    script = load_script("performance")
    monkeypatch.setattr(script.pyneat.Tensor, "from_numpy", lambda array, **options: (array, options))
    return script


def test_inputs_go_to_neat_channels_last_in_ev74_memory(script: ModuleType) -> None:
    inputs = {name: np.zeros(shape, np.float32) for name, shape in script.INPUT_SHAPES.items()}

    tensors = script.input_tensors(inputs)

    assert [array.shape for array, _ in tensors] == [(1, 1, 512, 128), (1, 1, 512, 256)] * 2
    assert all(options == {"copy": True, "memory": script.pyneat.TensorMemory.EV74} for _, options in tensors)


def test_the_benchmark_measures_one_fixed_val_pair(tmp_path: Path, script: ModuleType) -> None:
    counts = {f"s/{index}.jpg": 512 for index in range(4)} | {"s/4.jpg": 300}
    _write_val(tmp_path / "yfcc100m-superpoint-open-val", counts)

    (first, images), (second, _) = script.benchmark_pair(tmp_path), script.benchmark_pair(tmp_path)

    assert (first.name0, first.name1) == (second.name0, second.name1)
    assert "s/4.jpg" not in (first.name0, first.name1)
    assert [array.shape for image in images for array in image] == [(512, 2), (512, 256)] * 2


def test_the_model_takes_tensors_without_image_preprocessing(script: ModuleType) -> None:
    options = script.tensor_options()

    assert options.preprocess.kind is script.pyneat.InputKind.Tensor
    off = script.pyneat.AutoFlag.Off
    assert (options.preprocess.resize.enable, options.preprocess.normalize.enable) == (off, off)
    assert options.preprocess.color_convert.enable is off


def _assignment_returns(script: ModuleType, assignment: np.ndarray) -> None:
    """Make the Model return this assignment for the pair."""
    script.pyneat.Model.return_value.run.return_value = [SimpleNamespace(to_numpy=lambda copy: assignment)]


def _run_main(script: ModuleType, dataset: Path, monkeypatch: pytest.MonkeyPatch) -> list:
    """Run main() on the dataset and return what it passed to from_performance and saved."""
    saved: list = []
    monkeypatch.setattr(script.model_report, "from_performance", lambda benchmark, models, **options: (
        saved.append((benchmark, models, options)) or SimpleNamespace(save=saved.append)
    ))
    argv = ["script.py", "--mpk", "m.tar.gz", "--dataset", f"yfcc100m-superpoint-open-val={dataset}", "--output", "out"]
    monkeypatch.setattr("sys.argv", argv)
    script.main()
    return saved


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_non_finite_assignment_fails_before_the_benchmark(
    value: float, tmp_path: Path, script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_val(tmp_path / "yfcc100m-superpoint-open-val", {f"s/{index}.jpg": 512 for index in range(4)})
    assignment = np.zeros((1, 512, 512), np.float32)
    assignment[0, 5, 9] = value
    _assignment_returns(script, assignment)

    with pytest.raises(RuntimeError, match="NaN or infinite"):
        _run_main(script, tmp_path, monkeypatch)
    script.pyneat.Model.return_value.benchmark.assert_not_called()


def test_one_core_benchmark_of_the_encoded_pair_gives_the_report(
    tmp_path: Path, script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_val(tmp_path / "yfcc100m-superpoint-open-val", {f"s/{index}.jpg": 512 for index in range(4)})
    _assignment_returns(script, np.zeros((1, 512, 512), np.float32))

    (benchmark, models, options), output = _run_main(script, tmp_path, monkeypatch)

    model = script.pyneat.Model.return_value
    request = script.pyneat.BenchmarkOptions.return_value
    model.benchmark.assert_called_once_with(request)
    assert (request.num_samples, request.min_duration_ms) == (1000, 60000)
    assert (request.include_mla_layer_stats, request.include_mla_stage_stats) == (True, True)
    pair, images = script.benchmark_pair(tmp_path)
    expected = script.matcher_inputs(*images)
    for (array, _), name in zip(request.inputs, script.INPUT_SHAPES, strict=True):
        np.testing.assert_array_equal(array, expected[name])
    assert (benchmark, models, output) == (model.benchmark.return_value, {"model": model}, "out")
    assert options["workload"].startswith(f"yfcc100m-superpoint-open-val pair {pair.name0} and {pair.name1}")
    assert "Not timed: the CPU's keypoint encoding and mutual-match extraction" in options["workload"]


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
