r"""Benchmark one compiled RAFT-Stereo realtime MPK with Neat Core on a Scene Flow test pair and save its report.

The input is one pair of the Scene Flow finalpass test list, chosen with random.Random(0): its views read as RGB and
joined side by side into one 1920x540 frame, the model's own input size. Inside the measured pipeline, Neat's image
route stretches the frame to the model input, which leaves it as it is, and applies the ImageNet mean and std.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/raft_stereo_realtime.

    ~/pyneat/bin/python models/raft_stereo_realtime/scripts/performance.py \
        --mpk build/raft_stereo_realtime/w16a16/model/raft_stereo_realtime_w16a16_mpk.tar.gz \
        --dataset scene-flow-val=/media/nvme/datasets/scene-flow-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import RaftStereoRealtime
from model_inputs.frame import read_rgb
from model_inputs.package import model_package

# Each line names a pair's left view, right view and left-view disparity, relative to the dataset directory.
TEST_LIST = "sceneflow_finalpass_test.txt"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="scene-flow-val=<extracted directory>")
    parser.add_argument("--output", required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset_dir: Path) -> tuple[str, np.ndarray, np.ndarray]:
    """One test pair's left view name and its left and right RGB views, chosen with a fixed seed so every run measures
    the same input."""
    lines = (dataset_dir / TEST_LIST).read_text(encoding="utf-8").splitlines()
    pairs = [line.split()[:2] for line in lines if line.strip()]
    if not pairs:
        raise SystemExit(f"{dataset_dir / TEST_LIST} lists no pairs")

    left, right = random.Random(0).choice(pairs)

    return left, read_rgb(dataset_dir / left), read_rgb(dataset_dir / right)


def benchmark(
    model: RaftStereoRealtime, left_rgb: np.ndarray, right_rgb: np.ndarray, sample: str
) -> model_report.Report:
    """Measure the configured model on one pair after its runner has closed."""
    benchmark_options = pyneat.BenchmarkOptions()
    benchmark_options.num_samples = 1_000
    benchmark_options.min_duration_ms = 60_000
    benchmark_options.include_mla_layer_stats = True
    benchmark_options.include_mla_stage_stats = True
    benchmark_options.inputs = [model.stereo_tensor(left_rgb, right_rgb)]

    height, width = left_rgb.shape[:2]
    workload = (
        f"{sample} and its right view, side by side in a {2 * width}x{height} RGB frame, Neat preprocessing "
        "stretched to the model input. Not timed: joining the views on the CPU, copying the disparity "
        "to NumPy and validating it."
    )

    return model_report.from_performance(
        model.model.benchmark(benchmark_options), {"model": model.model}, workload=workload
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    left_name, left_rgb, right_rgb = load_inputs(args.dataset_dir)
    height, width = left_rgb.shape[:2]

    with model_package("raft_stereo_realtime", {"model": args.mpk}) as model_package_dir:
        with RaftStereoRealtime(model_package_dir, max_view_width=width, max_view_height=height) as model:
            model.infer(left_rgb, right_rgb)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(model, left_rgb, right_rgb, f"{args.dataset_id} pair {left_name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
