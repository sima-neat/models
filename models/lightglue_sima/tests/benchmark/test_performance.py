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
    """performance.py, with each Neat tensor standing for its array and options."""
    script = load_script("performance")
    monkeypatch.setattr(script.pyneat.Tensor, "from_numpy", lambda array, **options: (array, options))
    return script


def test_inputs_go_to_neat_as_copies_in_ev74_memory(script: ModuleType) -> None:
    inputs = script.matcher_inputs(_image(1), _image(2))

    tensors = script.input_tensors(inputs)

    assert [array.shape for array, _ in tensors] == [(1, 1, 512, 128), (1, 1, 512, 256)] * 2
    assert all(options == {"copy": True, "memory": script.pyneat.TensorMemory.EV74} for _, options in tensors)
    # PyNeat under NumPy 2.5 fails to copy an array with a zero stride, which [None, None] can give.
    assert all(array.flags.c_contiguous and 0 not in array.strides for array, _ in tensors)
    for (array, _), name in zip(tensors, script.INPUT_SHAPES, strict=True):
        np.testing.assert_array_equal(array, inputs[name])


def test_the_benchmark_measures_the_seeded_usable_val_pair(tmp_path: Path, script: ModuleType) -> None:
    _write_val(tmp_path / "yfcc100m-superpoint-open-val", COUNTS)
    expected = script.matcher_inputs(_image(1), _image(2))

    pair, inputs = script.benchmark_pair(tmp_path)

    # random.Random(0) picks the second of the three usable pairs; s/3.jpg and s/4.jpg is left out.
    assert (pair.name0, pair.name1) == ("s/1.jpg", "s/2.jpg")
    assert list(inputs) == list(script.INPUT_SHAPES)
    for name, array in inputs.items():
        np.testing.assert_array_equal(array, expected[name])


def test_the_model_takes_tensors_without_image_preprocessing(script: ModuleType) -> None:
    options = script.tensor_options()

    assert options.preprocess.kind is script.pyneat.InputKind.Tensor
    off = script.pyneat.AutoFlag.Off
    assert (options.preprocess.resize.enable, options.preprocess.normalize.enable) == (off, off)
    assert options.preprocess.color_convert.enable is off


def _run_main(script: ModuleType, dataset: str, monkeypatch: pytest.MonkeyPatch) -> list:
    """Run main() with this --dataset and return what it passed to from_performance and saved."""
    saved: list = []
    monkeypatch.setattr(script.model_report, "from_performance", lambda benchmark, models, **options: (
        saved.append((benchmark, models, options)) or SimpleNamespace(save=saved.append)
    ))
    monkeypatch.setattr("sys.argv", ["script.py", "--mpk", "m.tar.gz", "--dataset", dataset, "--output", "out"])
    script.main()
    return saved


def test_one_core_benchmark_of_the_encoded_pair_gives_the_report(
    tmp_path: Path, script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_val(tmp_path / "yfcc100m-superpoint-open-val", COUNTS)
    expected = script.matcher_inputs(_image(1), _image(2))

    (benchmark, models, options), output = _run_main(
        script, f"yfcc100m-superpoint-open-val={tmp_path}", monkeypatch
    )

    model = script.pyneat.Model.return_value
    (mpk, model_options), _ = script.pyneat.Model.call_args
    assert mpk == "m.tar.gz"
    assert model_options.preprocess.kind is script.pyneat.InputKind.Tensor
    request = script.pyneat.BenchmarkOptions.return_value
    model.benchmark.assert_called_once_with(request)
    model.run.assert_not_called()
    assert (request.num_samples, request.min_duration_ms) == (1000, 60000)
    assert (request.include_mla_layer_stats, request.include_mla_stage_stats) == (True, True)
    for (array, _), name in zip(request.inputs, script.INPUT_SHAPES, strict=True):
        np.testing.assert_array_equal(array, expected[name])
    assert (benchmark, models, output) == (model.benchmark.return_value, {"model": model}, "out")
    assert options["workload"].startswith("yfcc100m-superpoint-open-val pair s/1.jpg and s/2.jpg")
    assert "the Model only, on the tensor route" in options["workload"]
    assert "Not timed: the CPU's keypoint encoding and mutual-match extraction" in options["workload"]


def test_another_dataset_is_refused(tmp_path: Path, script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="--dataset must be yfcc100m-superpoint-open-val"):
        _run_main(script, f"other={tmp_path}", monkeypatch)
    script.pyneat.Model.assert_not_called()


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
