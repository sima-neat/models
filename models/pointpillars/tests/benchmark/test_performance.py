from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from model_registry.model_tests import measured_shortfalls


def test_mpk_arguments_name_exactly_both_components(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("performance")

    mpks = script.parse_mpks(["backbone=/data/backbone_mpk.tar.gz", "pfn=/data/pfn_mpk.tar.gz"])

    assert mpks == {"pfn": Path("/data/pfn_mpk.tar.gz"), "backbone": Path("/data/backbone_mpk.tar.gz")}
    with pytest.raises(SystemExit, match="exactly pfn=<path> and backbone=<path>"):
        script.parse_mpks(["pfn=/data/pfn_mpk.tar.gz"])


def test_the_benchmark_input_is_the_conversion_checks_synthetic_pillars(
    load_script: Callable[[str], ModuleType],
) -> None:
    script, surgery = load_script("performance"), load_script("surgery")

    pillars, rows, cols = script.benchmark_pillars()

    expected_points, _, expected_rows, expected_cols = surgery.synthetic_voxels(script.BENCHMARK_SEED)
    assert script.BENCHMARK_PILLARS == surgery.SYNTHETIC_PILLARS
    assert (rows == expected_rows).all() and (cols == expected_cols).all()
    expected = surgery.synthetic_pillars(script.BENCHMARK_SEED)[0].transpose(1, 2, 0)
    np.testing.assert_allclose(pillars, expected, atol=1e-6)
    assert not pillars[script.BENCHMARK_PILLARS :].any()
    assert len(expected_points) == script.BENCHMARK_PILLARS


def test_the_scatter_puts_each_pillars_features_in_its_cell(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("performance")
    monkeypatch.setattr(
        script.pyneat, "Tensor", SimpleNamespace(from_numpy=lambda grid, **options: grid.copy()), raising=False
    )
    monkeypatch.setattr(script.pyneat, "TensorLayout", SimpleNamespace(HWC="HWC"), raising=False)
    monkeypatch.setattr(script.pyneat, "TensorMemory", SimpleNamespace(EV74="EV74"), raising=False)
    features = np.arange(script.MAX_PILLARS * script.PILLAR_FEATURES, dtype=np.float32)
    features = features.reshape(1, script.MAX_PILLARS, 1, script.PILLAR_FEATURES)
    rows, cols = np.array([0, 495, 7]), np.array([0, 431, 300])

    grid = script.Scatter(rows, cols)(SimpleNamespace(to_numpy=lambda copy: features))

    assert grid.shape == (script.GRID_ROWS, script.GRID_COLS, script.PILLAR_FEATURES)
    for pillar, (row, col) in enumerate(zip(rows, cols, strict=True)):
        np.testing.assert_array_equal(grid[row, col], features[0, pillar, 0])
    assert np.count_nonzero(grid.any(axis=-1)) == len(rows)


def test_each_component_alone_runs_on_the_whole_models_input(
    load_script: Callable[[str], ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = load_script("performance")
    monkeypatch.setattr(script.pyneat, "BenchmarkOptions", SimpleNamespace, raising=False)
    monkeypatch.setattr(script.model_report, "log", lambda message: None)
    monkeypatch.setattr(
        script.model_report, "from_performance", lambda benchmark, models, **kw: (benchmark, models, kw)
    )
    measured = []

    class Model:
        def benchmark(self, options):
            measured.append(options)
            return SimpleNamespace(fps=100.0, latency_ms=10.0)

    benchmark, models, options = script.measure_component("backbone", Model(), ["grid"])

    assert measured[0].inputs == ["grid"]
    assert measured[0].include_mla_layer_stats and measured[0].include_mla_stage_stats
    assert measured[0].num_samples == script.COMPONENT_SAMPLES
    assert list(models) == ["backbone"]
    assert "grid" in options["workload"]


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_measures_the_whole_model_and_each_component(performance: dict[str, Any]) -> None:
    assert performance["metrics"]["throughput_fps"] > 0
    assert "Not timed:" in performance["workload"]
    assert list(performance["components"]) == ["pfn", "backbone"]
    for item in performance["components"].values():
        plan = item["execution_plan"]
        assert (plan["schema"], plan["schema_version"]) == ("sima.neat.execution_plan", 1)
        assert plan["nodes"] and plan["edges"]


def test_mla_stats_collected(performance: dict[str, Any]) -> None:
    for component_id, item in performance["components"].items():
        layer_stats, stage_stats = item["mla_layer_stats"], item["mla_stage_stats"]
        assert (layer_stats["status"], stage_stats["status"]) == ("ok", "ok"), component_id
        assert any(layer["latency_us"] > 0 for layer in layer_stats["layers"]), component_id
        assert stage_stats["stages"], component_id
