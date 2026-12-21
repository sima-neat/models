"""Benchmark one compiled PatchCore Wide ResNet-50-2 MPK with Neat Core on an MVTec AD test image and save its report.

See docs/getting-started.md for DevKit setup and commands.
"""

# Copied from models/dino_resnet_50/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import PatchcoreWideResnet_50_2
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

# <category>/test/<defect type or good>/<image>.png
TEST_IMAGES = "*/test/*/*.png"


def benchmark(extractor: PatchcoreWideResnet_50_2, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [extractor.frame_tensor(frame)]

    workload = (
        f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing (bilinear stretch to "
        "224x224, ImageNet normalization), PatchCore Wide ResNet-50-2 returning its 28x28 grid of patch features. "
        "Not timed: CPU image decoding and 720p letterboxing, copying the features to NumPy and validating them, "
        "and PatchCore's memory bank search, which accuracy.py runs on the CPU."
    )

    return model_report.from_performance(
        extractor.model.benchmark(options),
        {"model": extractor.model},
        workload=workload,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_frame(args.dataset_dir, ".", pattern=TEST_IMAGES)

    with model_package("patchcore_wide_resnet_50_2", {"model": args.mpk}) as model_package_dir:
        with PatchcoreWideResnet_50_2(model_package_dir) as extractor:
            # The class's output checks stop the stage before timing if the runner fails.
            extractor.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(extractor, frame, f"{args.dataset_id} {image.relative_to(args.dataset_dir).as_posix()}")

    report.save(args.output)


if __name__ == "__main__":
    main()
