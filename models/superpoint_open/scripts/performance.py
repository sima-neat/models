r"""Benchmark SuperPoint Open with native decoding on a grayscale tensor prepared from an HPatches frame.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/superpoint_open.

    ~/pyneat/bin/python models/superpoint_open/scripts/performance.py \
        --mpk build/superpoint_open/w8a8/model/superpoint_open_w8a8_mpk.tar.gz \
        --dataset hpatches-val=/media/nvme/datasets/hpatches-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it. For another build
profile, replace w8a8 in the paths.
"""

# Copied from models/yolo26n/scripts/performance.py

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import SuperpointOpen
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package

SPLIT = "val"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="hpatches-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path) -> tuple[Path, np.ndarray]:
    """Choose a reproducible image and letterbox it into a 720p frame."""
    images = sorted((dataset / SPLIT).glob("*/*.ppm"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {SPLIT}/")

    image = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame


def benchmark(extractor: SuperpointOpen, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [extractor.frame_tensor(frame)]

    postprocess = extractor.model.info().selection.selected_post_kind

    return model_report.from_performance(
        extractor.model.benchmark(options),
        {"model": extractor.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, 640x480 grayscale tensor, "
            f"SuperPoint decoder ({extractor.profile}, top {extractor.top_k}), {postprocess} post-processing. "
            "Not timed: loading and letterboxing the frame, resizing it on the CPU, weighted RGB to grayscale "
            "conversion, normalization, tensor creation, unpacking features, copying them to NumPy and validation."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    with model_package("superpoint_open", {"model": args.mpk}) as model_package_dir:
        with SuperpointOpen(model_package_dir) as extractor:
            # The class's output checks stop the stage before timing if the runner fails.
            extractor.infer(frame)

        # The runners are closed. Core can benchmark the model while its package is still available.
        report = benchmark(extractor, frame, f"{args.dataset_id} {image.parent.name}/{image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
