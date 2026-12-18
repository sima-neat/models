from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from model_registry.model_tests import measured_shortfalls


def test_mpk_arguments_name_exactly_both_components(load_script: Callable[[str], ModuleType]) -> None:
    script = load_script("performance")

    mpks = script.parse_mpks(["backbone=/data/backbone_mpk.tar.gz", "pfn=/data/pfn_mpk.tar.gz"])

    assert mpks == {"pfn": Path("/data/pfn_mpk.tar.gz"), "backbone": Path("/data/backbone_mpk.tar.gz")}
    with pytest.raises(SystemExit, match="exactly pfn=<path> and backbone=<path>"):
        script.parse_mpks(["pfn=/data/pfn_mpk.tar.gz"])


def test_each_component_has_its_own_core_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_script: Callable[[str], ModuleType]
) -> None:
    script = load_script("performance")
    monkeypatch.setattr(script.pyneat, "BenchmarkOptions", SimpleNamespace)
    monkeypatch.setattr(
        script.pyneat,
        "ModelOptions",
        lambda: SimpleNamespace(
            preprocess=SimpleNamespace(
                resize=SimpleNamespace(), normalize=SimpleNamespace(), color_convert=SimpleNamespace()
            )
        ),
    )
    measured, combined, saved = [], [], []

    class Model:
        def __init__(self, mpk, options):
            self.mpk, self.options = mpk, options

        def benchmark(self, options):
            measured.append((self.mpk, self.options, options))
            return SimpleNamespace(fps=100.0 * len(measured), latency_ms=10.0 / len(measured))

    monkeypatch.setattr(script.pyneat, "Model", Model)
    monkeypatch.setattr(
        script.model_report, "from_performance", lambda benchmark, models, **kw: (benchmark, models, kw)
    )
    monkeypatch.setattr(
        script.model_report,
        "from_component_performance",
        lambda reports: combined.append(reports) or SimpleNamespace(save=saved.append),
    )

    script.benchmark_components(
        {"pfn": Path("pfn.tar.gz"), "backbone": Path("backbone.tar.gz")}, tmp_path / "out"
    )

    assert [item[0] for item in measured] == ["pfn.tar.gz", "backbone.tar.gz"]
    assert all(item[1].preprocess.kind == script.pyneat.InputKind.Tensor for item in measured)
    assert all(not hasattr(options, "inputs") for _, _, options in measured)
    assert all(options.include_mla_layer_stats and options.include_mla_stage_stats for _, _, options in measured)
    assert list(combined[0]) == ["pfn", "backbone"]
    assert "Not timed" in combined[0]["backbone"][2]["workload"]
    assert saved == [tmp_path / "out"]


def test_performance_meets_its_expected_values(
    performance: dict[str, Any], model_dir: Path, build_profile: str
) -> None:
    assert measured_shortfalls(model_dir, "performance", build_profile, performance) == []


def test_performance_records_each_components_execution_plan(performance: dict[str, Any]) -> None:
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
