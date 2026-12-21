r"""Benchmark one compiled DETR ResNet-101 MPK on a COCO image in a 720p frame and save its report.

One sample is one infer() call: Neat's preprocessing, the model, Neat's native DETR box decoder, and the detections
copied to NumPy without the class indices COCO leaves unused.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/detr_resnet_101.

    ~/pyneat/bin/python models/detr_resnet_101/scripts/performance.py \
        --mpk build/detr_resnet_101/w8a8_mixed/model/detr_resnet_101_w8a8_mixed_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it. For another build
profile, replace w8a8_mixed in the paths.
"""

# Copied from models/detr_resnet_50/scripts/performance.py

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
from inference import DetrResnet101
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package
from model_report.pipeline import benchmark_pipeline

IMAGES = "val2017"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")
    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset_dir: Path) -> tuple[Path, np.ndarray]:
    """Choose a reproducible image and letterbox it into a 720p frame."""
    images = sorted((dataset_dir / IMAGES).glob("*.jpg"))
    if not images:
        raise SystemExit(f"{dataset_dir} has no images under {IMAGES}/")

    image = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame


def benchmark(detr: DetrResnet101, frame: np.ndarray, image_name: str) -> model_report.Report:
    """Time infer() on the frame, one complete set of detections at a time."""
    postprocess = detr.model.info().selection.selected_post_kind
    workload = (
        f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, Neat preprocessing, "
        f"DETR box decoder, top {detr.top_k} above {detr.score_threshold}, {postprocess} post-processing, and the "
        "detections copied to NumPy, validated and filtered to the COCO categories in use. "
        "Not timed: CPU image decoding and 720p letterboxing."
    )

    return benchmark_pipeline(
        lambda: detr.infer(frame),
        detr.model,
        close=detr.close,
        workload=workload,
        inputs=[detr.frame_tensor(frame)],
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    # The application's defaults size Neat's input buffers for the 720p frame and keep every query.
    with model_package("detr_resnet_101", {"model": args.mpk}) as model_package_dir:
        with DetrResnet101(model_package_dir) as detr:
            # The class's output checks stop the stage before timing if the runner fails.
            detr.infer(frame)

            report = benchmark(detr, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
