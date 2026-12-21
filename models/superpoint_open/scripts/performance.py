r"""Benchmark SuperPoint Open's compiled MPK with Neat's SuperPoint decoder on an HPatches image and save its report.

Core times the graph that inference.py configures: Neat resizes and scales the 720p grayscale frame, runs the MPK and
decodes the keypoints.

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

import model_report
import numpy as np
import pyneat
from inference import SuperpointOpen
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

SPLIT = "val"


def benchmark(extractor: SuperpointOpen, frame: np.ndarray, image_name: str) -> model_report.Report:
    model = extractor.model
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [extractor.frame_tensor(frame)]

    postprocess = model.info().selection.selected_post_kind

    return model_report.from_performance(
        model.benchmark(options),
        {"model": model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} grayscale frame, Neat preprocessing to 640x480, "
            f"SuperPoint decoder ({extractor.profile}, top {extractor.top_k}), {postprocess} post-processing. "
            "Not timed: CPU image decoding, 720p letterboxing and RGB to grayscale conversion, unpacking the features, "
            "copying them to NumPy and validating them."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(__doc__, argv)
    image, frame = load_inputs(args.dataset_dir, SPLIT)

    with model_package("superpoint_open", {"model": args.mpk}) as model_package_dir:
        with SuperpointOpen(model_package_dir) as extractor:
            # The class's output checks stop the stage before timing if the runner fails.
            extractor.infer(frame)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(extractor, frame, f"{args.dataset_id} {image.parent.name}/{image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
