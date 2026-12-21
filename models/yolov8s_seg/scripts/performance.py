r"""Benchmark YOLOv8s-seg on a COCO image, from the RGB frame to masks in frame pixels, and save its report.

One sample is one infer() call on the seeded image's 1280x720 frame. Neat letterboxes the frame, runs the MPK and
decodes boxes and 160x160 masks. The CPU then restores each mask to the frame.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/yolov8s_seg.

    ~/pyneat/bin/python models/yolov8s_seg/scripts/performance.py \
        --mpk build/yolov8s_seg/w8a8/model/yolov8s_seg_w8a8_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/yolov8s_seg/scripts/performance.py

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from inference import Yolov8sSeg
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package
from model_report.pipeline import benchmark_pipeline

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


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    workload = (
        f"{args.dataset_id} {image.name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing, "
        f"YoloV8Seg box decoder, top {Yolov8sSeg.TOP_K} scoring at least {Yolov8sSeg.SCORE_THRESHOLD}, "
        f"NMS at IoU {Yolov8sSeg.NMS_IOU_THRESHOLD}, "
        "masks restored to frame pixels on the CPU. Not timed: CPU image decoding and 720p letterboxing."
    )

    with model_package("yolov8s_seg", {"model": args.mpk}) as model_package_dir:
        with Yolov8sSeg(model_package_dir) as segmenter:
            # The class's output checks stop the stage before timing if the runner fails.
            segmenter.infer(frame)

            report = benchmark_pipeline(
                lambda: segmenter.infer(frame), segmenter.model, close=segmenter.close, workload=workload
            )

    report.save(args.output)


if __name__ == "__main__":
    main()
