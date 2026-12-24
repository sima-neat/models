"""Benchmark one compiled EfficientNet-Lite3 MPK on an ImageNet image and save its report.

See docs/getting-started.md for DevKit setup and commands.
"""

# Copied from models/efficientnet_lite0/scripts/performance.py

from __future__ import annotations

import model_report
import pyneat
from inference import EfficientnetLite3
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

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
            f"{image_name}, a {EfficientnetLite3.CROP}x{EfficientnetLite3.CROP} RGB crop of a "
            f"{FRAME_WIDTH}x{FRAME_HEIGHT} frame, normalization to [-1, 1] in Neat, {EfficientnetLite3.NUM_CLASSES} "
            "logits. Not timed: CPU image decoding, 720p letterboxing, bilinear resize of the shorter side to "
            f"{EfficientnetLite3.SHORTEST_EDGE} and center crop, copying the logits to NumPy and validating them."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_frame(args.dataset_dir, VALIDATION_SPLIT, pattern="*.JPEG")

    with model_package("efficientnet_lite3", {"model": args.mpk}) as model_package_dir:
        with EfficientnetLite3(model_package_dir) as classifier:
            classifier.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(classifier.model, classifier.image_inputs(frame), f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
