r"""Benchmark YOLOX-l's compiled MPK with Neat's YOLOX box decoder on a COCO image and save its report.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/yolox_l.

    ~/pyneat/bin/python models/yolox_l/scripts/performance.py \
        --mpk build/yolox_l/w8a8/model/yolox_l_w8a8_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/yolo26n/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import YoloxL
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

IMAGES = "val2017"


def benchmark(yolox: YoloxL, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [yolox.frame_tensor(frame)]

    postprocess = yolox.model.info().selection.selected_post_kind

    return model_report.from_performance(
        yolox.model.benchmark(options),
        {"model": yolox.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing, "
            f"YoloX box decoder, top {yolox.top_k} above {yolox.score_threshold}, "
            f"NMS IoU {yolox.NMS_IOU_THRESHOLD}, {postprocess} post-processing. "
            "Not timed: CPU image decoding and 720p letterboxing, unpacking detections, copying them to NumPy and "
            "validating them."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(__doc__, argv)
    image, frame = load_inputs(args.dataset_dir, IMAGES)

    with model_package("yolox_l", {"model": args.mpk}) as model_package_dir:
        with YoloxL(model_package_dir) as yolox:
            # The class's output checks stop the stage before timing if the runner fails.
            yolox.infer(frame)

        # The runners are closed. Core can benchmark the model while its package is still available.
        report = benchmark(yolox, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
