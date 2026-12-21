r"""Benchmark one compiled DINOv3 ConvNeXt Small MPK with Neat Core on an ImageNet image and save its report.

Core times one seeded ImageNet validation image in a 1280x720 frame, from RGB pixels to the class and patch embeddings.
Neat resizes and normalizes the frame inside the measurement.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/dinov3_convnext_small.

    ~/pyneat/bin/python models/dinov3_convnext_small/scripts/performance.py \
        --mpk build/dinov3_convnext_small/w16a16/model/dinov3_convnext_small_w16a16_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/dinov3_vit_s_16/scripts/performance.py

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import Dinov3ConvnextSmall
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package

VALIDATION_SPLIT = "val2012"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    # The benchmark runner passes the package's resources, here only the license. The benchmark reads none of them.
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


def benchmark(embedder: Dinov3ConvnextSmall, frame: np.ndarray, image_name: str) -> model_report.Report:
    """Measure the configured model on the frame after the prediction's runner closes."""
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [embedder.frame_tensor(frame)]

    workload = (
        f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing (antialiased bilinear stretch "
        "to 224x224, ImageNet normalization), DINOv3 ConvNeXt Small returning its class and patch embeddings. "
        "Not timed: CPU image decoding and 720p letterboxing, copying the embeddings to NumPy and validating them."
    )

    return model_report.from_performance(
        embedder.model.benchmark(options),
        {"model": embedder.model},
        workload=workload,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    with model_package("dinov3_convnext_small", {"model": args.mpk}) as model_package_dir:
        with Dinov3ConvnextSmall(model_package_dir) as embedder:
            # The class's output checks stop the stage before timing if the runner fails.
            embedder.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(embedder, frame, f"{args.dataset_id} {image.parent.name}/{image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
