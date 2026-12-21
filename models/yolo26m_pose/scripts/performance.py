r"""Benchmark YOLO26m-pose with Neat's YOLO26 pose decoder on a COCO person image and save its report.

One sample is the seeded image's 1280x720 RGB frame. INT8 builds letterbox the frame in Neat; BF16 builds letterbox
it to 640x640 on the CPU before Neat normalization.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/yolo26m_pose.

    ~/pyneat/bin/python models/yolo26m_pose/scripts/performance.py \
        --mpk build/yolo26m_pose/w8a8/model/yolo26m_pose_w8a8_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/yolo26n_pose/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import Yolo26mPose
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

ANNOTATIONS = "annotations/person_keypoints_val2017.json"
IMAGES = "val2017"


def benchmark(pose: Yolo26mPose, frame: np.ndarray, image_name: str) -> model_report.Report:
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
    args = parse_args(argv, __doc__)
    image, frame = load_inputs(args.dataset_dir, ANNOTATIONS, IMAGES)

    with model_package("yolo26m_pose", {"model": args.mpk}) as model_package_dir:
        with Yolo26mPose(model_package_dir) as pose:
            # The class's output checks stop the stage before timing if the runner fails.
            pose.infer(frame)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(pose, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
