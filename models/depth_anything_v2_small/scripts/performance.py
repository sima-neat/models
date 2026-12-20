r"""Benchmark one compiled Depth Anything V2 Small MPK with Neat Core on an NYU Depth V2 image and save its report.

The host scales the image to [0, 1], resizes it bicubically to 686x518 and applies ImageNet normalization, as
accuracy.py does. Neat quantizes the prepared tensor inside the measured pipeline.

Set up the DevKit shell as in step 7 of docs/getting-started.md.
Run from /media/nvme/neat-tests/depth_anything_v2_small.

    ~/pyneat/bin/python models/depth_anything_v2_small/scripts/performance.py \
        --mpk build/depth_anything_v2_small/w8a8_mixed/model/depth_anything_v2_small_w8a8_mixed_mpk.tar.gz \
        --dataset nyu-depth-v2-val=/media/nvme/datasets/nyu-depth-v2-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it. For another build
profile, replace w8a8_mixed in the paths.
"""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/performance.py

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import DepthAnythingV2Small
from model_inputs.frame import read_rgb
from model_inputs.package import model_package

IMAGES = "test"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="nyu-depth-v2-val=<extracted directory>")
    parser.add_argument("--output", required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset_dir: Path) -> tuple[Path, np.ndarray]:
    """One test-split image, chosen with a fixed seed so every run measures the same input."""
    images = sorted((dataset_dir / IMAGES).glob("rgb_*.jpg"))
    if not images:
        raise SystemExit(f"{dataset_dir} has no images under {IMAGES}/")

    image = random.Random(0).choice(images)

    return image, read_rgb(image)


def benchmark(model: DepthAnythingV2Small, image_rgb: np.ndarray, sample: str) -> model_report.Report:
    """Measure the configured model on one prepared image after its runner has closed."""
    benchmark_options = pyneat.BenchmarkOptions()
    benchmark_options.num_samples = 1_000
    benchmark_options.min_duration_ms = 60_000
    benchmark_options.include_mla_layer_stats = True
    benchmark_options.include_mla_stage_stats = True
    benchmark_options.inputs = [model.image_tensor(image_rgb)]

    height, width = image_rgb.shape[:2]
    workload = (
        f"{sample}, a {width}x{height} RGB image scaled to [0, 1], resized bicubically to 686x518 and "
        "ImageNet-normalized on the host, then quantized by Neat. Not timed: the host resize and normalization, "
        "and copying the inverse depth to NumPy and validating it."
    )

    return model_report.from_performance(
        model.model.benchmark(benchmark_options), {"model": model.model}, workload=workload
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, image_rgb = load_inputs(args.dataset_dir)

    with model_package("depth_anything_v2_small", {"model": args.mpk}) as model_package_dir:
        with DepthAnythingV2Small(model_package_dir) as model:
            model.infer(image_rgb)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(model, image_rgb, f"{args.dataset_id} {image.relative_to(args.dataset_dir)}")

    report.save(args.output)


if __name__ == "__main__":
    main()
