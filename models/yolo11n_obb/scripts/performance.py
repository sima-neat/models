"""Benchmark YOLO11n-obb on one 720p DOTA frame on a Modalix DevKit.

See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import Yolo11nObb
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

IMAGES = "val/images"


def benchmark(detector: Yolo11nObb, frame: np.ndarray, image_name: str) -> model_report.Report:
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
            f"YoloV8Obb box decoder, top {detector.TOP_K} above {detector.SCORE_THRESHOLD}, NMS at probabilistic IoU "
            f"{detector.NMS_IOU}, {postprocess} post-processing. "
            f"Not timed: {not_timed}"
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_frame(args.dataset_dir, IMAGES)

    with model_package("yolo11n_obb", {"model": args.mpk}) as model_package_dir:
        with Yolo11nObb(model_package_dir, max_frame_width=FRAME_WIDTH, max_frame_height=FRAME_HEIGHT) as detector:
            detector.infer(frame)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(detector, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
