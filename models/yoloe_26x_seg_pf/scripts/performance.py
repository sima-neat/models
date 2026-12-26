"""Benchmark YOLOE-26-seg-pf with Neat Core on a fixed 720p frame.

See docs/getting-started.md for DevKit setup and benchmark commands.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import model_report
import numpy as np
import pyneat
from inference import Yoloe26xSegPf
from model_inputs.frame import FRAME_HEIGHT, FRAME_WIDTH
from model_inputs.package import model_package, runtime_directory

MODEL_ID = Path(__file__).resolve().parents[1].name
FRAME_SEED = 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The model declares no accuracy dataset, so the command takes no --dataset."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="directory holding the package's model/vocabulary.npz")
    return parser.parse_args(argv)


def fixed_frame() -> np.ndarray:
    """The benchmark input: a 1280x720 RGB frame of smooth colors from a fixed seed, the same in every run.

    The runner passes a dataset only to a model with an accuracy dataset, and none fits the 4585 names. Core's
    timing does not depend on the frame's content here: it times the graph's raw heads, and the CPU decode is not
    timed (on the DevKit, 2026-12-26, the s size ran 139.9 and 208.8 images/s on this frame and 140.8 and 209.2 on
    the val2017 frame other image models pick, w16a16 and w8a8_mixed).
    """
    coarse = np.random.default_rng(FRAME_SEED).integers(0, 256, (9, 16, 3), dtype=np.uint8)
    return cv2.resize(coarse, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_CUBIC)


def benchmark(yoloe: Yoloe26xSegPf, frame: np.ndarray) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = [yoloe.frame_tensor(frame)]

    return model_report.from_performance(
        yoloe.model.benchmark(options),
        {"model": yoloe.model},
        workload=(
            f"a fixed {FRAME_WIDTH}x{FRAME_HEIGHT} RGB frame of smooth seeded colors (the model declares no dataset), "
            f"already letterboxed to {yoloe.IMAGE_SIZE}x{yoloe.IMAGE_SIZE} and scaled to [0, 1]; input quantization "
            "and the model's raw heads. Not timed: the CPU letterbox and scaling, which keep Ultralytics' rounding and "
            "resampling where Neat's letterbox does not, copying the heads to NumPy, scoring "
            f"the vocabulary where strides 8 and 16 propose objects above {yoloe.proposal_threshold}, each cell's best "
            f"name above {yoloe.score_threshold}, class-agnostic NMS {yoloe.iou_threshold} to the top {yoloe.top_k}, "
            "the masks, and restoring boxes and masks to frame pixels."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    frame = fixed_frame()
    vocabulary = runtime_directory(args.mpk, args.resources, component="model", folder="model", marker="vocabulary.npz")

    with model_package(MODEL_ID, {"model": args.mpk}, {"model": vocabulary}) as model_package_dir:
        with Yoloe26xSegPf(model_package_dir) as yoloe:
            # The class's output checks stop the stage before timing if the model fails.
            yoloe.infer(frame)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(yoloe, frame)

    report.save(args.output)


if __name__ == "__main__":
    main()
