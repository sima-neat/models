"""Benchmark RetinaFace MobileNet 0.25's compiled MPK on a WIDER FACE image.

See docs/getting-started.md for setup and commands.
"""

from __future__ import annotations

import model_report
import numpy as np
import pyneat
from inference import RetinafaceMobilenet_0_25
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, load_frame
from model_inputs.package import model_package
from model_report.performance import parse_performance_args

DATASET = "wider-face-val"
IMAGES = "WIDER_val/images"
# The images sit one event folder below IMAGES.
IMAGE_PATTERN = "*/*.jpg"


def benchmark(retinaface: RetinafaceMobilenet_0_25, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [retinaface.frame_tensor(frame)]

    postprocess = retinaface.model.info().selection.selected_post_kind

    return model_report.from_performance(
        retinaface.model.benchmark(options),
        {"model": retinaface.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing, nine raw heads, "
            f"{postprocess} post-processing. "
            "Not timed: CPU image decoding and 720p letterboxing, copying the heads to NumPy, and decoding them on "
            f"the CPU into faces: anchors, scores above {retinaface.score_threshold}, NMS at IoU "
            f"{retinaface.NMS_IOU_THRESHOLD} and the map back to the frame."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_performance_args(__doc__, argv)
    # The archive extracts to one wider-face-val/ folder. Take that folder or the directory holding it.
    root = args.dataset_dir / DATASET if (args.dataset_dir / DATASET).is_dir() else args.dataset_dir
    image, frame = load_frame(root, IMAGES, IMAGE_PATTERN)

    with model_package("retinaface_mobilenet_0_25", {"model": args.mpk}) as model_package_dir:
        with RetinafaceMobilenet_0_25(model_package_dir) as retinaface:
            # The class's output checks stop the stage before timing if the runner fails.
            retinaface.infer(frame)

        # The runners are closed. Core can benchmark the model while its package is still available.
        report = benchmark(retinaface, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
