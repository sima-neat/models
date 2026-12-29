"""Benchmark FCN-HRNet-W18's compiled MPK with Neat's semantic segmentation decoder on an ADE20K image.

See docs/getting-started.md for DevKit setup and benchmark commands.
"""

# Copied from models/segformer_b0_ade_512/scripts/performance.py

from __future__ import annotations

from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import FcnHrnetW18
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

DATASET = "ade20k-val"
IMAGES = "images/validation"


def load_input(dataset_dir: Path) -> tuple[Path, np.ndarray]:
    root = dataset_dir / DATASET if (dataset_dir / DATASET).is_dir() else dataset_dir

    return load_frame(root, IMAGES)


def benchmark(segmenter: FcnHrnetW18, frame: np.ndarray, dataset_id: str, image: Path) -> model_report.Report:
    benchmark_options = pyneat.BenchmarkOptions()
    benchmark_options.num_samples = 1_000
    benchmark_options.min_duration_ms = 60_000
    benchmark_options.include_mla_layer_stats = True
    benchmark_options.include_mla_stage_stats = True
    benchmark_options.inputs = [segmenter.frame_tensor(frame)]

    postprocess = segmenter.model.info().selection.selected_post_kind
    workload = (
        f"{dataset_id} {image.name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing stretched "
        f"to 512x512, {postprocess} post-processing to a {segmenter.output_width}x{segmenter.output_height} "
        "class map. Not timed: CPU image decoding, 720p letterboxing, copying the class map to NumPy and "
        "validating its shape and class range."
    )

    return model_report.from_performance(
        segmenter.model.benchmark(benchmark_options), {"model": segmenter.model}, workload=workload
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_input(args.dataset_dir)

    with model_package("fcn_hrnet_w18", {"model": args.mpk}) as model_package_dir:
        with FcnHrnetW18(model_package_dir) as segmenter:
            segmenter.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(segmenter, frame, args.dataset_id, image)

    report.save(args.output)


if __name__ == "__main__":
    main()
