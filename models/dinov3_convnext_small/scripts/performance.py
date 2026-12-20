r"""Benchmark one compiled DINOv3 ConvNeXt Small MPK with Neat Core on an ImageNet image and save its report.

Core times the model on one seeded ImageNet validation image, prepared on the CPU with the accuracy transform. That
transform is not timed, and the script prints its mean time separately.

Set up the DevKit shell as in step 7 of docs/getting-started.md, with requirements-performance.txt installed.
Run from /media/nvme/neat-tests/dinov3_convnext_small.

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
import time
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import Dinov3ConvnextSmall
from model_inputs.frame import read_rgb
from model_inputs.package import model_package

VALIDATION_SPLIT = "val2012"
# Enough calls for a stable mean of a step that takes milliseconds.
TRANSFORM_RUNS = 100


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
    """One val2012 image, chosen with a fixed seed so every run measures the same input, as HWC uint8 RGB."""
    images = sorted((dataset / VALIDATION_SPLIT).glob("*.JPEG"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {VALIDATION_SPLIT}/")

    path = random.Random(0).choice(images)

    return path, read_rgb(path)


def transform_ms(image: np.ndarray) -> float:
    """Mean CPU time of the accuracy transform on one image, which the measurement excludes."""
    started = time.perf_counter()
    for _ in range(TRANSFORM_RUNS):
        Dinov3ConvnextSmall.prepare_image(image)

    return (time.perf_counter() - started) * 1000 / TRANSFORM_RUNS


def benchmark(embedder: Dinov3ConvnextSmall, image: np.ndarray, image_name: str) -> model_report.Report:
    """Measure the configured model on the prepared image after the prediction's runner closes."""
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = embedder.image_inputs(image)

    height, width = image.shape[:2]
    workload = (
        f"{image_name}, {width}x{height} RGB prepared on the CPU as float32 224x224x3: antialiased bilinear resize "
        "straight to 224x224 and ImageNet normalization; input quantization, DINOv3 ConvNeXt Small returning its class "
        "and patch embeddings and tensor conversions. "
        "Not timed: image decoding, the CPU resize and normalization, and copying and validating the class and "
        "patch embeddings."
    )

    return model_report.from_performance(
        embedder.model.benchmark(options),
        {"model": embedder.model},
        workload=workload,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image_path, image = load_inputs(args.dataset_dir)

    with model_package("dinov3_convnext_small", {"model": args.mpk}) as model_package_dir:
        with Dinov3ConvnextSmall(model_package_dir) as embedder:
            # The class's output checks stop the stage before timing if the runner fails.
            embedder.infer(image)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(embedder, image, f"{args.dataset_id} {image_path.parent.name}/{image_path.name}")

    print(f"CPU transform: {transform_ms(image):.2f} ms per image, mean of {TRANSFORM_RUNS} runs", flush=True)
    report.save(args.output)


if __name__ == "__main__":
    main()
