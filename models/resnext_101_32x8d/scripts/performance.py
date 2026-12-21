r"""Benchmark one compiled ResNeXt-101 32x8d MPK on an ImageNet image and save its report.

Core times the pipeline infer() runs: Neat's normalization of a 224x224 crop, the model and its logits. The crop comes
from a seeded ImageNet validation image in a 1280x720 frame. The CPU resizes and crops it before timing.

Set up the DevKit shell as in step 7 of docs/getting-started.md, with requirements-performance.txt installed.
Run from /media/nvme/neat-tests/resnext_101_32x8d.

    ~/pyneat/bin/python models/resnext_101_32x8d/scripts/performance.py \
        --mpk build/resnext_101_32x8d/w8a8/model/resnext_101_32x8d_w8a8_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/resnet_18/scripts/performance.py

from __future__ import annotations

import model_report
import pyneat
from inference import Resnext_101_32x8d
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

VALIDATION_SPLIT = "val2012"


def benchmark(model: pyneat.Model, inputs: list[pyneat.Tensor], image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = inputs

    return model_report.from_performance(
        model.benchmark(options),
        {"model": model},
        workload=(
            f"{image_name}, a {Resnext_101_32x8d.CROP}x{Resnext_101_32x8d.CROP} RGB crop of a "
            f"{FRAME_WIDTH}x{FRAME_HEIGHT} frame, ImageNet normalization in Neat, "
            f"{Resnext_101_32x8d.NUM_CLASSES} logits. Not timed: CPU image decoding, 720p letterboxing, "
            f"bilinear resize of the shorter side to {Resnext_101_32x8d.SHORTEST_EDGE} and center crop, "
            "copying the logits to NumPy and validating them."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, __doc__)
    image, frame = load_inputs(args.dataset_dir, VALIDATION_SPLIT)

    with model_package("resnext_101_32x8d", {"model": args.mpk}) as model_package_dir:
        with Resnext_101_32x8d(model_package_dir) as classifier:
            # The class's output checks stop the stage before timing if the runner fails.
            classifier.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(classifier.model, classifier.image_inputs(frame), f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
