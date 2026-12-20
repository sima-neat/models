r"""Benchmark YOLO26l-pose's compiled MPK on a COCO person image and save its report.

One sample is the seeded image's 720p frame, letterboxed to 640x640 float32, through the MPK to its raw head outputs.
The CPU letterbox and the NumPy decode are not timed.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/yolo26l_pose.

    ~/pyneat/bin/python models/yolo26l_pose/scripts/performance.py \
        --mpk build/yolo26l_pose/w8a8/model/yolo26l_pose_w8a8_mpk.tar.gz \
        --dataset coco-2017-val=/media/nvme/datasets/coco-2017-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/yolo26n_pose/scripts/performance.py

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import Yolo26lPose
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package

ANNOTATIONS = "annotations/person_keypoints_val2017.json"
IMAGES = "val2017"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path) -> tuple[Path, np.ndarray]:
    """Choose, with a fixed seed, a val2017 image with a labelled person, as pose accuracy scores, in a 720p frame."""
    coco = json.loads((dataset / ANNOTATIONS).read_text(encoding="utf-8"))
    labelled = sorted({annotation["image_id"] for annotation in coco["annotations"] if annotation["num_keypoints"]})
    if not labelled:
        raise SystemExit(f"{dataset / ANNOTATIONS} labels no person keypoints")

    file_names = {record["id"]: record["file_name"] for record in coco["images"]}
    image = dataset / IMAGES / file_names[random.Random(0).choice(labelled)]
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame


def benchmark(pose: Yolo26lPose, frame: np.ndarray, image_name: str) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [pose.input_tensor(frame)]

    postprocess = pose.model.info().selection.selected_post_kind

    return model_report.from_performance(
        pose.model.benchmark(options),
        {"model": pose.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, letterboxed to 640x640 and scaled to "
            f"[0, 1] on the CPU; MPK to raw head outputs, {postprocess} post-processing. "
            f"Not timed: the CPU letterbox, and the NumPy decode of the top {pose.TOP_K} people above "
            f"{pose.SCORE_THRESHOLD} and their mapping to frame pixels."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    with model_package("yolo26l_pose", {"model": args.mpk}) as model_package_dir:
        with Yolo26lPose(model_package_dir) as pose:
            # The class's output checks stop the stage before timing if the runner fails.
            pose.infer(frame)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(pose, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
