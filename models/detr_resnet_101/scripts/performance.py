r"""Benchmark DETR ResNet-101's compiled MPK with Neat's DETR box decoder on a COCO image and save its report.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/detr_resnet_101.

    ~/pyneat/bin/python models/detr_resnet_101/scripts/performance.py \
        --mpk build/detr_resnet_101/w8a8_mixed/model/detr_resnet_101_w8a8_mixed_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it. For another build
profile, replace w8a8_mixed in the paths.
"""

# Copied from models/detr_resnet_50/scripts/performance.py

import model_report
import numpy as np
import pyneat
from inference import DetrResnet101
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

IMAGES = "val2017"


def benchmark(detr: DetrResnet101, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [detr.frame_tensor(frame)]

    model = detr.model
    postprocess = model.info().selection.selected_post_kind

    return model_report.from_performance(
        model.benchmark(options),
        {"model": model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing, "
            f"DETR box decoder, top {detr.top_k} above {detr.score_threshold}, {postprocess} post-processing. "
            "Not timed: CPU image decoding and 720p letterboxing, unpacking detections, copying them to NumPy, "
            "validating them and dropping unused COCO categories."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, __doc__)
    image, frame = load_inputs(args.dataset_dir, IMAGES)

    with model_package("detr_resnet_101", {"model": args.mpk}) as model_package_dir:
        with DetrResnet101(model_package_dir) as detr:
            # The class's output checks stop the stage before timing if the runner fails.
            detr.infer(frame)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(detr, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
