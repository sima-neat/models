"""Benchmark SSD-MobileNet V2's compiled MPK with Neat's Ssd box decoder on a COCO image.

See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import SsdMobilenetV2
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

IMAGES = "val2017"


def benchmark(detector: SsdMobilenetV2, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [detector.frame_tensor(frame)]

    postprocess = detector.model.info().selection.selected_post_kind

    return model_report.from_performance(
        detector.model.benchmark(options),
        {"model": detector.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing, "
            f"Ssd box decoder, top {detector.top_k} above {detector.score_threshold}, "
            f"NMS IoU {detector.NMS_IOU_THRESHOLD}, {postprocess} post-processing. "
            "Not timed: CPU image decoding and 720p letterboxing, unpacking detections, copying them to NumPy and "
            "validating them."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    image, frame = load_frame(args.dataset_dir, IMAGES)

    with model_package("ssd_mobilenet_v2", {"model": args.mpk}) as model_package_dir:
        with SsdMobilenetV2(model_package_dir) as detector:
            # The class's output checks stop the stage before timing if the runner fails.
            detector.infer(frame)

        # The runners are closed. Core can benchmark the model while its package is still available.
        report = benchmark(detector, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
