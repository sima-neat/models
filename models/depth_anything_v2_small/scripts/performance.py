r"""Benchmark one compiled Depth Anything V2 Small MPK with Neat Core on an NYU Depth V2 image and save its report.

Core times one seeded test image in a 1280x720 frame, from RGB pixels to relative inverse depth. Neat resizes and
normalizes the frame inside the measurement.

Set up the DevKit shell as in step 7 of docs/getting-started.md.
Run from /media/nvme/neat-tests/depth_anything_v2_small.

    ~/pyneat/bin/python models/depth_anything_v2_small/scripts/performance.py \
        --mpk build/depth_anything_v2_small/w8a16/model/depth_anything_v2_small_w8a16_mpk.tar.gz \
        --dataset nyu-depth-v2-val=/media/nvme/datasets/nyu-depth-v2-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it. For another build
profile, replace w8a16 in the paths.
"""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import DepthAnythingV2Small
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

IMAGES = "test"


def benchmark(model: DepthAnythingV2Small, frame: np.ndarray, sample: str) -> model_report.Report:
    """Measure the configured model on the frame after its runner has closed."""
    benchmark_options = pyneat.BenchmarkOptions()
    benchmark_options.num_samples = 1_000
    benchmark_options.min_duration_ms = 60_000
    benchmark_options.include_mla_layer_stats = True
    benchmark_options.include_mla_stage_stats = True
    benchmark_options.inputs = [model.frame_tensor(frame)]

    workload = (
        f"{sample} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing (bicubic stretch to "
        f"{model.GRID_WIDTH}x{model.GRID_HEIGHT}, ImageNet normalization), relative inverse depth. Not timed: CPU "
        "image decoding and 720p letterboxing, copying the inverse depth to NumPy and validating it."
    )

    return model_report.from_performance(
        model.model.benchmark(benchmark_options), {"model": model.model}, workload=workload
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, __doc__)
    image, frame = load_inputs(args.dataset_dir, IMAGES)

    with model_package("depth_anything_v2_small", {"model": args.mpk}) as model_package_dir:
        with DepthAnythingV2Small(model_package_dir) as model:
            model.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(model, frame, f"{args.dataset_id} {image.relative_to(args.dataset_dir)}")

    report.save(args.output)


if __name__ == "__main__":
    main()
