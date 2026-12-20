r"""Benchmark YOLOv8n-seg's compiled MPK on a COCO image and save its report.

One sample is the seeded image's 720p frame, letterboxed to 640x640 float32, through the MPK to its raw head outputs:
float32 heads after the MPK's post-processing, or for w8a8 the quantized input through the MLA to its int8 heads. The
CPU letterbox, the w8a8 heads' CPU dequantization, and the NumPy selection and mask decoding are not timed.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/yolov8n_seg.

    ~/pyneat/bin/python models/yolov8n_seg/scripts/performance.py \
        --mpk build/yolov8n_seg/w8a8/model/yolov8n_seg_w8a8_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import Yolov8nSeg
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package

IMAGES = "val2017"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path) -> tuple[Path, np.ndarray]:
    """Choose a reproducible val2017 image and letterbox it into a 720p frame."""
    images = sorted((dataset / IMAGES).glob("*.jpg"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {IMAGES}/")

    image = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame


def benchmark(segmenter: Yolov8nSeg, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [pyneat.Tensor.from_numpy(segmenter.prepare_image(frame), copy=True)]

    if segmenter.int8_heads:
        timed = "quantized and run on the MLA, ending at its int8 heads"
        untimed = "the CPU letterbox, the CPU dequantization of the int8 heads"
    else:
        postprocess = segmenter.model.info().selection.selected_post_kind
        timed = f"MPK to raw head outputs, {postprocess} post-processing"
        untimed = "the CPU letterbox"

    return model_report.from_performance(
        segmenter.model.benchmark(options),
        {"model": segmenter.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, letterboxed to 640x640 and scaled to "
            f"[0, 1] on the CPU; {timed}. "
            f"Not timed: {untimed}, and the NumPy decode of class scores above {segmenter.SCORE_THRESHOLD}, "
            f"class-aware NMS at IoU {segmenter.NMS_IOU_THRESHOLD} keeping at most {segmenter.TOP_K} detections, "
            "and their masks and boxes in frame pixels."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    with model_package("yolov8n_seg", {"model": args.mpk}) as model_package_dir:
        with Yolov8nSeg(model_package_dir) as segmenter:
            # The class's output checks stop the stage before timing if the runner fails.
            segmenter.infer(frame)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(segmenter, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
