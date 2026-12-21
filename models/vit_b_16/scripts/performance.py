r"""Benchmark one compiled ViT-B/16 MPK with Neat Core on an ImageNet image and save its report.

Core times one seeded ImageNet validation image in a 1280x720 frame, from RGB pixels to logits. Neat resizes and
normalizes the frame inside the measurement.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/vit_b_16.

    ~/pyneat/bin/python models/vit_b_16/scripts/performance.py \
        --mpk build/vit_b_16/w8a16/model/vit_b_16_w8a16_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/resnet_18/scripts/performance.py

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import VitB16
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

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
    args = parse_args(argv, __doc__)
    image, frame = load_inputs(args.dataset_dir, VALIDATION_SPLIT)

    with model_package("vit_b_16", {"model": args.mpk}) as model_package_dir:
        with VitB16(model_package_dir) as classifier:
            # The class's output checks stop the stage before timing if the runner fails.
            classifier.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(classifier, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
