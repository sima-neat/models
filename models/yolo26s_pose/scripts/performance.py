"""Benchmark YOLO26s-pose on one 720p COCO person frame on a Modalix DevKit.

See docs/getting-started.md for setup and commands.
"""

# Copied from models/yolo26n_pose/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import Yolo26sPose
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from model_report.performance import parse_performance_args
from utils.performance_helpers import load_inputs

ANNOTATIONS = "annotations/person_keypoints_val2017.json"
IMAGES = "val2017"


def benchmark(pose: Yolo26sPose, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [pose.frame_tensor(frame)]

    postprocess = pose.model.info().selection.selected_post_kind
    if pose.uses_cpu_letterbox:
        preprocessing = "Neat normalization"
        not_timed = (
            f"CPU image decoding, 720p letterboxing, CPU letterboxing to {pose.INPUT_SIZE}x{pose.INPUT_SIZE}, "
            "unpacking, un-letterboxing, copying and validating people."
        )
    else:
        preprocessing = "Neat preprocessing"
        not_timed = (
            "CPU image decoding and 720p letterboxing, unpacking people, copying them to NumPy and validating them."
        )

    return model_report.from_performance(
        pose.model.benchmark(options),
        {"model": pose.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, {preprocessing}, YoloV26Pose decoder, "
            f"top {pose.TOP_K} people scoring at least {pose.SCORE_THRESHOLD}, {postprocess} post-processing. "
            f"Not timed: {not_timed}"
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_inputs(args.dataset_dir, ANNOTATIONS, IMAGES)

    with model_package("yolo26s_pose", {"model": args.mpk}) as model_package_dir:
        with Yolo26sPose(model_package_dir) as pose:
            # The class's output checks stop the stage before timing if the runner fails.
            pose.infer(frame)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(pose, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
