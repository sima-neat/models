"""Benchmark one compiled RegNetX-3.2GF MPK on an ImageNet image and save its report.

See docs/getting-started.md for DevKit setup and commands.
"""

# Copied from models/regnet_x_400mf/scripts/performance.py

from __future__ import annotations

import model_report
import pyneat
from inference import RegnetX_3_2gf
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
            f"{image_name}, a {RegnetX_3_2gf.CROP}x{RegnetX_3_2gf.CROP} RGB crop of a {FRAME_WIDTH}x{FRAME_HEIGHT} "
            f"frame, ImageNet normalization in Neat, {RegnetX_3_2gf.NUM_CLASSES} logits. Not timed: CPU image "
            f"decoding, 720p letterboxing, bicubic resize of the shorter side to {RegnetX_3_2gf.SHORTEST_EDGE} and "
            "center crop, copying the logits to NumPy and validating them."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_frame(args.dataset_dir, VALIDATION_SPLIT, pattern="*.JPEG")

    with model_package("regnet_x_3_2gf", {"model": args.mpk}) as model_package_dir:
        with RegnetX_3_2gf(model_package_dir) as classifier:
            # The class's output checks stop the stage before timing if the runner fails.
            classifier.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(classifier.model, classifier.image_inputs(frame), f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
