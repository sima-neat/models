"""Benchmark one compiled ViT-B/16 MPK with Neat Core on an ImageNet image and save its report.

See docs/getting-started.md for DevKit setup and commands.
"""

# Copied from models/resnet_18/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import VitB16
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

VALIDATION_SPLIT = "val2012"


def benchmark(classifier: VitB16, frame: np.ndarray, image_name: str) -> model_report.Report:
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
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing (bilinear "
            "resize to 224x224 without keeping the aspect ratio, normalization to [-1, 1]), "
            f"{classifier.NUM_CLASSES} logits. Not timed: CPU image decoding and 720p letterboxing, copying the "
            "logits to NumPy and validating them."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_frame(args.dataset_dir, VALIDATION_SPLIT, pattern="*.JPEG")

    with model_package("vit_b_16", {"model": args.mpk}) as model_package_dir:
        with VitB16(model_package_dir) as classifier:
            # The class's output checks stop the stage before timing if the runner fails.
            classifier.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(classifier, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
