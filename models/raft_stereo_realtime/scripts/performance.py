"""Benchmark a compiled RAFT-Stereo (realtime) MPK on a 720p Scene Flow stereo pair with Neat Core.

See docs/getting-started.md for DevKit setup and commands.
"""

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import RaftStereoRealtime
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from model_report.performance import parse_performance_args
from utils.performance_helpers import load_inputs

# Each line names a pair's left view, right view and left-view disparity, relative to the dataset directory.
TEST_LIST = "sceneflow_finalpass_test.txt"


def benchmark(
    stereo: RaftStereoRealtime, left_rgb: np.ndarray, right_rgb: np.ndarray, pair: str
) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [stereo.stereo_tensor(left_rgb, right_rgb)]

    workload = (
        f"{pair} and its right view, joined as one {2 * FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing "
        f"(stretch to {2 * stereo.GRID_WIDTH}x{stereo.GRID_HEIGHT}, ImageNet normalization), disparity map. Not timed: "
        "CPU image decoding, scaling to 720p and joining the views, copying the disparity to NumPy and validating it."
    )

    model = stereo.model

    return model_report.from_performance(model.benchmark(options), {"model": model}, workload=workload)


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    left_name, left_rgb, right_rgb = load_inputs(args.dataset_dir, TEST_LIST)

    with model_package("raft_stereo_realtime", {"model": args.mpk}) as model_package_dir:
        with RaftStereoRealtime(model_package_dir, max_view_width=FRAME_WIDTH, max_view_height=FRAME_HEIGHT) as stereo:
            stereo.infer(left_rgb, right_rgb)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(stereo, left_rgb, right_rgb, f"{args.dataset_id} pair {left_name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
