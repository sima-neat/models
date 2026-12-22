"""Benchmark a compiled YuNet-s MPK on a 720p WIDER FACE frame with Neat Core.

See docs/getting-started.md for DevKit setup and commands.
"""

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import YunetS
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

DATASET = "wider-face-val"
IMAGES = "WIDER_val/images"


def benchmark(model: YunetS, frame: np.ndarray, sample: str) -> model_report.Report:
    benchmark_options = pyneat.BenchmarkOptions()
    benchmark_options.num_samples = 1_000
    benchmark_options.min_duration_ms = 60_000
    benchmark_options.include_mla_layer_stats = True
    benchmark_options.include_mla_stage_stats = True
    benchmark_options.inputs = [model.frame_tensor(frame)]

    postprocess = model.model.info().selection.selected_post_kind
    workload = (
        f"{sample} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat letterbox to {model.INPUT_SIZE}x{model.INPUT_SIZE}"
        f" with zero padding and BGR pixel values, the 12 raw head maps with {postprocess} post-processing. Not timed: "
        "CPU image decoding and 720p letterboxing, copying the head maps to NumPy, the FaceDetectorYN decode, NMS and "
        "mapping the faces back to frame pixels."
    )

    return model_report.from_performance(
        model.model.benchmark(benchmark_options), {"model": model.model}, workload=workload
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    # The archive extracts to one wider-face-val/ folder; take that folder or the directory holding it.
    root = args.dataset_dir / DATASET if (args.dataset_dir / DATASET).is_dir() else args.dataset_dir
    image, frame = load_frame(root, IMAGES, "*/*.jpg")

    with model_package("yunet_s", {"model": args.mpk}) as model_package_dir:
        with YunetS(model_package_dir) as model:
            model.infer(frame)

        # The runner is closed. Core can benchmark the model while its package stays in place.
        report = benchmark(model, frame, f"{args.dataset_id} {image.parent.name}/{image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
