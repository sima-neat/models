"""Benchmark a compiled Depth Anything V2 Small 518x392 MPK on a 720p NYU Depth V2 frame with Neat Core.

See docs/getting-started.md for DevKit setup and commands.
"""

# Copied from models/depth_anything_v2_small/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import DepthAnythingV2Small392x518
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

IMAGES = "test"


def benchmark(model: DepthAnythingV2Small392x518, frame: np.ndarray, sample: str) -> model_report.Report:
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
    args = parse_performance_args(__doc__, argv)
    image, frame = load_frame(args.dataset_dir, IMAGES, "rgb_*.jpg")

    with model_package("depth_anything_v2_small_392x518", {"model": args.mpk}) as model_package_dir:
        with DepthAnythingV2Small392x518(model_package_dir) as model:
            model.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(model, frame, f"{args.dataset_id} {image.relative_to(args.dataset_dir)}")

    report.save(args.output)


if __name__ == "__main__":
    main()
