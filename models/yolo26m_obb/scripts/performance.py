r"""Benchmark YOLO26m-obb's compiled MPK on one DOTA image and save its report.

One sample is the seeded image's whole 1280x720 frame, from RGB pixels in memory to merged boxes: both of its
1024x1024 windows through Neat's preprocessing, the MPK and Neat's box decoder, then the merge on the CPU.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/yolo26m_obb.

    ~/pyneat/bin/python models/yolo26m_obb/scripts/performance.py \
        --mpk build/yolo26m_obb/w8a8/model/yolo26m_obb_w8a8_mpk.tar.gz \
        --dataset dota-v1-0-val=/media/nvme/datasets/dota-v1-0-val \
        --output results/performance

It writes results/performance/model-report.json, with a benchmark-report.json of the timings beside it.
"""

# Copied from models/yolo26n_obb/scripts/performance.py

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from inference import Yolo26mObb
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package
from model_report import Report
from model_report.pipeline import benchmark_pipeline

IMAGES = "val/images"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="dota-v1-0-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path) -> tuple[Path, np.ndarray]:
    """Choose a DOTA val image with a fixed seed and letterbox it into a 720p frame."""
    images = sorted((dataset / IMAGES).glob("*.jpg"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {IMAGES}/")

    image = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame


def benchmark(obb: Yolo26mObb, frame: np.ndarray, image_name: str) -> Report:
    windows = obb.tile_windows(FRAME_WIDTH, FRAME_HEIGHT)

    return benchmark_pipeline(
        lambda: obb.infer(frame),
        obb.model,
        close=obb.close,
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, cut into {len(windows)} windows that run in "
            f"turn: Neat preprocessing, the MPK and the YoloV26Obb box decoder, best {obb.TOP_K} box-class pairs above "
            f"{obb.SCORE_THRESHOLD} without NMS. The CPU then merges the windows at "
            f"probabilistic IoU {obb.MERGE_IOU}. Not timed: CPU image decoding and 720p letterboxing."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    with model_package("yolo26m_obb", {"model": args.mpk}) as model_package_dir, Yolo26mObb(model_package_dir) as obb:
        report = benchmark(obb, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
