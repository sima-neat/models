r"""Benchmark YOLO26l-obb's compiled MPK on one window of a DOTA image and save its report.

One sample is the first of the two windows cut from the seeded image's 720p frame, letterboxed to 1024x1024 float32,
through the MPK to its raw head outputs, so a 1280x720 frame needs two samples. The CPU tiling and letterbox, and the
NumPy decode and merge, are not timed.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/yolo26l_obb.

    ~/pyneat/bin/python models/yolo26l_obb/scripts/performance.py \
        --mpk build/yolo26l_obb/w8a8/model/yolo26l_obb_w8a8_mpk.tar.gz \
        --dataset dota-v1-0-val=/media/nvme/datasets/dota-v1-0-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it.
"""

# Copied from models/yolo26n_obb/scripts/performance.py

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from inference import Yolo26lObb
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH, letterbox_to_720p, read_rgb
from model_inputs.package import model_package

IMAGES = "val/images"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="dota-v1-0-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path) -> tuple[Path, np.ndarray]:
    """Choose a DOTA val image with a fixed seed and letterbox it into a 720p frame."""
    images = sorted((dataset / IMAGES).glob("*.jpg"))
    if not images:
        raise SystemExit(f"{dataset} has no images under {IMAGES}/")

    image = random.Random(0).choice(images)
    frame = letterbox_to_720p(read_rgb(image))

    return image, frame


def benchmark(obb: Yolo26lObb, frame: np.ndarray, image_name: str) -> model_report.Report:
    windows = obb.tile_windows(FRAME_WIDTH, FRAME_HEIGHT)
    x0, y0, x1, y1 = windows[0]

    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [obb.window_tensor(frame[y0:y1, x0:x1])]

    postprocess = obb.model.info().selection.selected_post_kind

    return model_report.from_performance(
        obb.model.benchmark(options),
        {"model": obb.model},
        workload=(
            f"{image_name} in a {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame, the first of its {len(windows)} windows, "
            f"letterboxed to 1024x1024 and scaled to [0, 1] on the CPU; MPK to raw head outputs, {postprocess} "
            f"post-processing. One sample is one window. Not timed: the CPU tiling and letterbox, and the NumPy "
            f"decode of the top {obb.TOP_K} pairs above {obb.SCORE_THRESHOLD}, the mapping to frame pixels and the "
            f"merge of windows at probabilistic IoU {obb.MERGE_IOU}."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image, frame = load_inputs(args.dataset_dir)

    with model_package("yolo26l_obb", {"model": args.mpk}) as model_package_dir:
        with Yolo26lObb(model_package_dir) as obb:
            # The class's output checks stop the stage before timing if the runner fails.
            obb.infer(frame)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(obb, frame, f"{args.dataset_id} {image.name}")

    report.save(args.output)


if __name__ == "__main__":
    main()
