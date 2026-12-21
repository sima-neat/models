r"""Benchmark one compiled RAFT-Stereo realtime MPK with Neat on a Scene Flow test pair and save its report.

The input is one pair of the Scene Flow finalpass test list, chosen with random.Random(0), as two 1280x720 RGB views.
One timed prediction is infer(): the CPU joins the views, Neat resizes and normalizes the joined frame, the model runs,
and the disparity map is copied and checked.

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
from inference import RaftStereoRealtime
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package
from model_report.pipeline import benchmark_pipeline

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
    """Choose a reproducible test pair. Returns the left view's name and both views as 720p RGB frames."""
    lines = (dataset_dir / TEST_LIST).read_text(encoding="utf-8").splitlines()
    pairs = [line.split()[:2] for line in lines if line.strip()]
    if not pairs:
        raise SystemExit(f"{dataset_dir / TEST_LIST} lists no pairs")

    left, right = random.Random(0).choice(pairs)

    # Scene Flow views have the frame's aspect ratio, so they fill it and the views stay rectified.
    left_rgb, right_rgb = (letterbox_to_720p(read_rgb(dataset_dir / view)) for view in (left, right))

    return left, left_rgb, right_rgb


def benchmark(
    model: RaftStereoRealtime, left_rgb: np.ndarray, right_rgb: np.ndarray, sample: str
) -> model_report.Report:
    """Time infer() on the pair, one complete disparity map at a time."""
    workload = (
        f"{sample} and its right view as two {FRAME_WIDTH}x{FRAME_HEIGHT} RGB views, joined side by side on the CPU, "
        f"Neat preprocessing (stretch to {2 * model.GRID_WIDTH}x{model.GRID_HEIGHT}, ImageNet normalization), and the "
        "disparity copied to NumPy and validated. Not timed: CPU image decoding and scaling to 720p."
    )

    return benchmark_pipeline(
        lambda: model.infer(left_rgb, right_rgb),
        model.model,
        close=model.close,
        workload=workload,
        inputs=[model.stereo_tensor(left_rgb, right_rgb)],
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    left_name, left_rgb, right_rgb = load_inputs(args.dataset_dir)

    with model_package("raft_stereo_realtime", {"model": args.mpk}) as model_package_dir:
        with RaftStereoRealtime(model_package_dir, max_view_width=FRAME_WIDTH, max_view_height=FRAME_HEIGHT) as model:
            # The class's output checks stop the stage before timing if the runner fails.
            model.infer(left_rgb, right_rgb)

            report = benchmark(model, left_rgb, right_rgb, f"{args.dataset_id} pair {left_name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
