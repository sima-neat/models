r"""Benchmark one compiled RAFT-Stereo realtime MPK with Neat Core on a Scene Flow test pair and save its report.

The input is one pair of the Scene Flow finalpass test list, chosen with random.Random(0), as two 1280x720 RGB views.
The CPU joins them side by side before the measurement. Core times the joined frame through Neat's resize and
normalization and the model, up to the disparity map.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/raft_stereo_realtime.

    ~/pyneat/bin/python models/raft_stereo_realtime/scripts/performance.py \
        --mpk build/raft_stereo_realtime/w16a16/model/raft_stereo_realtime_w16a16_mpk.tar.gz \
        --dataset scene-flow-val=/media/nvme/datasets/scene-flow-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import RaftStereoRealtime
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

# Each line names a pair's left view, right view and left-view disparity, relative to the dataset directory.
TEST_LIST = "sceneflow_finalpass_test.txt"


def benchmark(
    stereo: RaftStereoRealtime, left_rgb: np.ndarray, right_rgb: np.ndarray, pair: str
) -> model_report.Report:
    """Measure the configured model on the pair after its runner has closed."""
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
    args = parse_args(argv, __doc__)
    left_name, left_rgb, right_rgb = load_inputs(args.dataset_dir, TEST_LIST)

    with model_package("raft_stereo_realtime", {"model": args.mpk}) as model_package_dir:
        with RaftStereoRealtime(model_package_dir, max_view_width=FRAME_WIDTH, max_view_height=FRAME_HEIGHT) as stereo:
            stereo.infer(left_rgb, right_rgb)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(stereo, left_rgb, right_rgb, f"{args.dataset_id} pair {left_name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
