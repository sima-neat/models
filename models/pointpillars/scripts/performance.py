"""Benchmark PointPillars' pillar feature network and backbone, each alone, with Neat's benchmark API.

PointPillars has no benchmark dataset: the Dataset Registry holds no LiDAR point clouds. Each component therefore runs
on Core's synthetic input of its own shape, a [12000, 32, 10] tensor of decorated pillars for the pillar feature
network and a [496, 432, 64] bird's-eye-view canvas for the backbone, through the package's float32 interface with
its BF16 casts. The steps between and after them, voxelize, scatter, anchor decode and NMS, run in the application
and are not timed. Each component reports its own latency, throughput, telemetry and MLA statistics.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import model_report
import pyneat

COMPONENT_IDS = ("pfn", "backbone")  # same as surgery.COMPONENT_IDS
NUM_SAMPLES = 1000
MIN_DURATION_MS = 60000
WORKLOADS = {
    "pfn": "Core's synthetic [12000, 32, 10] float32 pillars, 12,000 pillars of 32 points, cast to BF16 and back; "
    "Not timed: voxelize and point decoration",
    "backbone": "Core's synthetic [496, 432, 64] float32 bird's-eye-view canvas, cast to BF16 and back; "
    "Not timed: pillar scatter, anchor decode and rotated NMS",
}


def tensor_options() -> pyneat.ModelOptions:
    """Each component's input is a tensor the application builds, with no image preprocessing."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Tensor
    options.preprocess.resize.enable = pyneat.AutoFlag.Off
    options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
    options.preprocess.normalize.enable = pyneat.AutoFlag.Off
    return options


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or set(mpks) != set(COMPONENT_IDS):
        raise SystemExit("--mpk must name exactly pfn=<path> and backbone=<path>")
    return {component_id: Path(mpks[component_id]) for component_id in COMPONENT_IDS}


def benchmark_components(mpks: dict[str, Path], output: Path) -> None:
    reports = {}
    for component_id in COMPONENT_IDS:
        model = pyneat.Model(str(mpks[component_id]), tensor_options())
        options = pyneat.BenchmarkOptions()
        options.num_samples = NUM_SAMPLES
        options.min_duration_ms = MIN_DURATION_MS
        options.include_mla_layer_stats = True
        options.include_mla_stage_stats = True
        benchmark = model.benchmark(options)
        reports[component_id] = model_report.from_performance(
            benchmark, {component_id: model}, workload=WORKLOADS[component_id]
        )
        print(f"{component_id}: {benchmark.fps:.1f}/s, mean latency {benchmark.latency_ms:.2f} ms", flush=True)
        del model
    model_report.from_component_performance(reports).save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for each component")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args()
    benchmark_components(parse_mpks(args.mpk), args.output)


if __name__ == "__main__":
    main()
