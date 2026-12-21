r"""Benchmark YOLO26m-obb's compiled MPK on one DOTA image and save its report.

One sample is the seeded image in one 1280x720 RGB frame, letterboxed to the 1024x1024 model input (through Neat on
INT8 builds and on the CPU before Neat normalization on BF16 builds), run through the MPK and decoded into rotated
boxes. The DOTA evaluation in accuracy.py cuts full-size images into windows instead.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/yolo26m_obb.

    ~/pyneat/bin/python models/yolo26m_obb/scripts/performance.py \
        --mpk build/yolo26m_obb/w8a8/model/yolo26m_obb_w8a8_mpk.tar.gz \
        --dataset dota-v1-0-val=/media/nvme/datasets/dota-v1-0-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/yolo26n_obb/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import Yolo26mObb
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

IMAGES = "val/images"


def benchmark(detector: Yolo26mObb, frame: np.ndarray, image_name: str) -> model_report.Report:
    model = detector.model

    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [detector.frame_tensor(frame)]

    postprocess = model.info().selection.selected_post_kind

    if detector.uses_cpu_letterbox:
        preprocess = "Neat normalization"
        not_timed = (
            f"CPU image decoding, 720p letterboxing, CPU letterboxing to {detector.INPUT_SIZE}x{detector.INPUT_SIZE}, "
            "unpacking, copying, un-letterboxing and validating detections, and accuracy.py's tiled DOTA evaluation."
        )
    else:
        preprocess = "Neat preprocessing"
        not_timed = (
            "CPU image decoding and 720p letterboxing, unpacking, copying and validating detections, and "
            "accuracy.py's tiled DOTA evaluation."
        )

    return model_report.from_performance(
        model.benchmark(options),
        {"model": model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, {preprocess}, "
            f"YoloV26Obb box decoder, top {detector.TOP_K} above {detector.SCORE_THRESHOLD}, {postprocess} "
            f"post-processing. Not timed: {not_timed}"
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, __doc__)
    image, frame = load_inputs(args.dataset_dir, IMAGES)

    with model_package("yolo26m_obb", {"model": args.mpk}) as model_package_dir:
        with Yolo26mObb(model_package_dir, max_frame_width=FRAME_WIDTH, max_frame_height=FRAME_HEIGHT) as detector:
            detector.infer(frame)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(detector, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
