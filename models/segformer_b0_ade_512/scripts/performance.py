r"""Benchmark one compiled SegFormer-B0 MPK with Neat Core on an ADE20K image and save its report.

The timed pipeline is what an application runs: Neat preprocessing, the MLA, and Neat's semantic-segmentation decode,
which resizes the class scores bilinearly to the 1280x720 frame and returns one class index per pixel.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/segformer_b0_ade_512.

    ~/pyneat/bin/python models/segformer_b0_ade_512/scripts/performance.py \
        --mpk build/segformer_b0_ade_512/w8a8_mixed/model/segformer_b0_ade_512_w8a8_mixed_mpk.tar.gz \
        --dataset ade20k-val=/media/nvme/datasets/ade20k-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it. For another build
profile, replace w8a8_mixed in the paths.
"""

from __future__ import annotations

from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import SegformerB0Ade512
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

DATASET = "ade20k-val"
IMAGES = "images/validation"


def benchmark(segmenter: SegformerB0Ade512, frame: np.ndarray, dataset_id: str, image: Path) -> model_report.Report:
    """Measure the configured model on one frame after its runners have closed."""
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
    args = parse_args(argv, __doc__, DATASET)
    image, frame = load_inputs(args.dataset_dir, DATASET, IMAGES)

    with model_package("segformer_b0_ade_512", {"model": args.mpk}) as model_package_dir:
        with SegformerB0Ade512(model_package_dir) as segmenter:
            segmenter.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(segmenter, frame, args.dataset_id, image)

    report.save(args.output)


if __name__ == "__main__":
    main()
