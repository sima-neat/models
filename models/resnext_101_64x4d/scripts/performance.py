r"""Benchmark one compiled ResNeXt-101 64x4d MPK with Neat Core on an ImageNet image and save its report.

Core times one seeded ImageNet validation image in a 1280x720 frame, from RGB pixels to logits. Neat resizes, crops and
normalizes the frame inside the measurement.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/resnext_101_64x4d.

    ~/pyneat/bin/python models/resnext_101_64x4d/scripts/performance.py \
        --mpk build/resnext_101_64x4d/w8a8/model/resnext_101_64x4d_w8a8_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/resnet_18/scripts/performance.py

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import Resnext_101_64x4d
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package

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


def benchmark(classifier: Resnext_101_64x4d, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [classifier.frame_tensor(frame)]

    return model_report.from_performance(
        classifier.model.benchmark(options),
        {"model": classifier.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing (antialiased bilinear "
            f"resize of the shorter side to {classifier.SHORTER_SIDE}, center crop, ImageNet normalization), "
            f"{classifier.NUM_CLASSES} logits. Not timed: CPU image decoding and 720p letterboxing, copying the "
            "logits to NumPy and validating them."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    with model_package("resnext_101_64x4d", {"model": args.mpk}) as model_package_dir:
        with Resnext_101_64x4d(model_package_dir) as classifier:
            # The class's output checks stop the stage before timing if the runner fails.
            classifier.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(classifier, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
