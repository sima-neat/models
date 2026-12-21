r"""Benchmark one compiled DA3-Small MPK with Neat Core on an NYU test image and save its report.

Core times one seeded test image in a 1280x720 frame, from RGB pixels to the depth and confidence maps. Neat resizes,
crops and normalizes the frame inside the measurement.

Set up the DevKit shell as in step 7 of docs/getting-started.md.
Run from /media/nvme/neat-tests/depth_anything_3_small_1view_378x504.

    build=build/depth_anything_3_small_1view_378x504/w8a16
    ~/pyneat/bin/python models/depth_anything_3_small_1view_378x504/scripts/performance.py \
        --mpk $build/model/depth_anything_3_small_1view_378x504_w8a16_mpk.tar.gz \
        --dataset nyu-depth-v2-default=/media/nvme/datasets/nyu-depth-v2-default \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import DepthAnything3Small1view378x504
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

DATASET = "nyu-depth-v2-default"
SPLITS = ("val", "cal", "test")


def benchmark(model: DepthAnything3Small1view378x504, frame: np.ndarray, sample: str) -> model_report.Report:
    """Measure the configured model on the frame after its runner has closed."""
    benchmark_options = pyneat.BenchmarkOptions()
    benchmark_options.num_samples = 1_000
    benchmark_options.min_duration_ms = 60_000
    benchmark_options.include_mla_layer_stats = True
    benchmark_options.include_mla_stage_stats = True
    benchmark_options.inputs = [model.frame_tensor(frame)]

    workload = (
        f"{sample} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing (antialiased bilinear resize to "
        f"cover {model.GRID_WIDTH}x{model.GRID_HEIGHT}, center crop, ImageNet normalization), depth and confidence "
        "maps. Not timed: CPU image decoding and 720p letterboxing, copying the maps to NumPy and validating them."
    )

    return model_report.from_performance(
        model.model.benchmark(benchmark_options), {"model": model.model}, workload=workload
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, __doc__, DATASET)
    image, frame = load_inputs(args.dataset_dir, SPLITS)

    with model_package("depth_anything_3_small_1view_378x504", {"model": args.mpk}) as model_package_dir:
        with DepthAnything3Small1view378x504(model_package_dir) as model:
            model.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        sample = f"{args.dataset_id} {image.parent.name}/{image.name}"
        report = benchmark(model, frame, sample)

    report.save(args.output)


if __name__ == "__main__":
    main()
