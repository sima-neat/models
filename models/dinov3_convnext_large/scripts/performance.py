"""Benchmark one compiled DINOv3 ConvNeXt Large MPK with Neat Core on an ImageNet image and save its report.

See docs/getting-started.md for DevKit setup and commands.
"""

# Copied from models/dinov3_vit_s_16/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import Dinov3ConvnextLarge
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

VALIDATION_SPLIT = "val2012"


def benchmark(embedder: Dinov3ConvnextLarge, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [embedder.frame_tensor(frame)]

    workload = (
        f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing (bilinear stretch "
        "to 224x224, ImageNet normalization), DINOv3 ConvNeXt Large returning its class and patch embeddings. "
        "Not timed: CPU image decoding and 720p letterboxing, copying the embeddings to NumPy and validating them."
    )

    return model_report.from_performance(
        embedder.model.benchmark(options),
        {"model": embedder.model},
        workload=workload,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_frame(args.dataset_dir, VALIDATION_SPLIT, pattern="*.JPEG")

    with model_package("dinov3_convnext_large", {"model": args.mpk}) as model_package_dir:
        with Dinov3ConvnextLarge(model_package_dir) as embedder:
            # The class's output checks stop the stage before timing if the runner fails.
            embedder.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(embedder, frame, f"{args.dataset_id} {image.parent.name}/{image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
