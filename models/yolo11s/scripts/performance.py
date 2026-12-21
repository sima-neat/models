r"""Benchmark YOLO11s's compiled MPK with Neat's YoloV8 box decoder on a COCO image and save its report.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/yolo11s.

    ~/pyneat/bin/python models/yolo11s/scripts/performance.py \
        --mpk build/yolo11s/w8a8/model/yolo11s_w8a8_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/yolo26n/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import Yolo11s
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

IMAGES = "val2017"


def benchmark(yolo: Yolo11s, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [yolo.frame_tensor(frame)]

    postprocess = yolo.model.info().selection.selected_post_kind

    return model_report.from_performance(
        yolo.model.benchmark(options),
        {"model": yolo.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing, "
            f"YoloV8 box decoder, top {yolo.top_k} above {yolo.score_threshold}, NMS IoU {yolo.nms_iou_threshold}, "
            f"{postprocess} post-processing. "
            "Not timed: CPU image decoding and 720p letterboxing, unpacking detections, copying them to NumPy and "
            "validating them."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, __doc__)
    image, frame = load_inputs(args.dataset_dir, images=IMAGES)

    with model_package("yolo11s", {"model": args.mpk}) as model_package_dir:
        with Yolo11s(model_package_dir) as yolo:
            # The class's output checks stop the stage before timing if the runner fails.
            yolo.infer(frame)

        # The runners are closed. Core can benchmark the model while its package is still available.
        report = benchmark(yolo, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
