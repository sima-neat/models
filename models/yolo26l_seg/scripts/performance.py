r"""Benchmark YOLO26l-seg's compiled MPK with Neat's YoloV26Seg decoder on a COCO image and save its report.

Core times Neat's letterbox, the MPK and the decoder, which returns boxes and 160x160 masks. It does not time the CPU
step that infer() adds, restoring each mask to frame pixels.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/yolo26l_seg.

    ~/pyneat/bin/python models/yolo26l_seg/scripts/performance.py \
        --mpk build/yolo26l_seg/w16a16/model/yolo26l_seg_w16a16_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import Yolo26lSeg
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

IMAGES = "val2017"


def benchmark(segmenter: Yolo26lSeg, frame: np.ndarray, image_name: str) -> model_report.Report:
    model = segmenter.model

    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [segmenter.frame_tensor(frame)]

    postprocess = model.info().selection.selected_post_kind

    return model_report.from_performance(
        model.benchmark(options),
        {"model": model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing, YoloV26Seg decoder "
            f"with {segmenter.MASK_SIZE}x{segmenter.MASK_SIZE} masks, top {segmenter.TOP_K} scoring at least "
            f"{segmenter.SCORE_THRESHOLD}, {postprocess} post-processing. "
            "Not timed: CPU image decoding and 720p letterboxing, unpacking, copying and validating detections, and "
            "restoring masks to frame pixels on the CPU."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, __doc__)
    image, frame = load_inputs(args.dataset_dir, IMAGES)

    with model_package("yolo26l_seg", {"model": args.mpk}) as model_package_dir:
        with Yolo26lSeg(model_package_dir) as segmenter:
            segmenter.infer(frame)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(segmenter, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
