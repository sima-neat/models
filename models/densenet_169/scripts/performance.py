r"""Benchmark one compiled DenseNet-169 MPK on an ImageNet image and save its report.

One sample is one infer() call on a seeded ImageNet validation image in a 1280x720 frame: the bicubic resize and center
crop on the CPU, Neat's normalization, the model, and its logits copied to NumPy and validated.

Set up the DevKit shell as in step 7 of docs/getting-started.md, with requirements-performance.txt installed.
Run from /media/nvme/neat-tests/densenet_169.

    ~/pyneat/bin/python models/densenet_169/scripts/performance.py \
        --mpk build/densenet_169/w8a8/model/densenet_169_w8a8_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/densenet_121/scripts/performance.py

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
from inference import Densenet169
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package
from model_report.pipeline import benchmark_pipeline

VALIDATION_SPLIT = "val2012"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path) -> tuple[Path, np.ndarray]:
    """Choose a reproducible val2012 image and letterbox it into a 720p frame."""
    images = sorted((dataset / VALIDATION_SPLIT).glob("*.JPEG"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {VALIDATION_SPLIT}/")

    path = random.Random(0).choice(images)

    frame = letterbox_to_720p(read_rgb(path))

    return path, frame


def benchmark(classifier: Densenet169, frame: np.ndarray, image_name: str) -> model_report.Report:
    """Time infer() on the frame, one complete prediction at a time."""
    workload = (
        f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, bicubic resize of the shorter side to "
        f"{classifier.SHORTEST_EDGE} and center crop to {classifier.CROP} on the CPU, ImageNet normalization in Neat, "
        f"and {classifier.NUM_CLASSES} logits copied to NumPy and validated. "
        "Not timed: CPU image decoding and 720p letterboxing."
    )

    return benchmark_pipeline(
        lambda: classifier.infer(frame),
        classifier.model,
        close=classifier.close,
        workload=workload,
        inputs=classifier.image_inputs(frame),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    with model_package("densenet_169", {"model": args.mpk}) as model_package_dir:
        with Densenet169(model_package_dir) as classifier:
            # The class's output checks stop the stage before timing if the runner fails.
            classifier.infer(frame)

            report = benchmark(classifier, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
