"""Benchmark a compiled LAS2-M MPK on a synthetic 640x352 stereo pair with Neat Core.

See docs/getting-started.md for DevKit setup and commands.
"""

# Copied from models/lightstereo_s/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import Las2M
from model_inputs.package import model_package
from utils.performance_helpers import parse_args, synthetic_pair


def benchmark(stereo: Las2M, left_rgb: np.ndarray, right_rgb: np.ndarray) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [stereo.stereo_tensor(left_rgb, right_rgb)]

    workload = (
        f"Synthetic stereo pair, joined as one {stereo.GRID_WIDTH}x{2 * stereo.GRID_HEIGHT} RGB frame, Neat "
        "preprocessing (ImageNet normalization, and the stretch to 960 or 1280 columns for a wide build), disparity "
        "map. Not timed: joining the views, copying the disparity to NumPy and validating it."
    )

    model = stereo.model

    return model_report.from_performance(model.benchmark(options), {"model": model}, workload=workload)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(__doc__, argv)
    # The 640-wide builds' own size, so Neat resizes nothing for them.
    left_rgb, right_rgb = synthetic_pair(Las2M.GRID_HEIGHT, Las2M.GRID_WIDTH)

    with model_package("las2_m", {"model": args.mpk}) as model_package_dir:
        with Las2M(model_package_dir, max_view_width=Las2M.GRID_WIDTH, max_view_height=Las2M.GRID_HEIGHT) as stereo:
            stereo.infer(left_rgb, right_rgb)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(stereo, left_rgb, right_rgb)

    report.save(args.output)


if __name__ == "__main__":
    main()
