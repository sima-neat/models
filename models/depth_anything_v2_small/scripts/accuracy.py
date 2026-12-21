r"""Measure Depth Anything V2 Small's relative depth on NYU Depth V2's official test split with its MPK on a board.

Run from /media/nvme/neat-tests/depth_anything_v2_small on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/depth_anything_v2_small/scripts/accuracy.py \
        --mpk model=build/depth_anything_v2_small/w8a16/model/depth_anything_v2_small_w8a16_mpk.tar.gz \
        --dataset nyu-depth-v2-val=/media/nvme/datasets/nyu-depth-v2-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

The protocol is the one Depth Anything's NYU-D numbers follow (MiDaS): the prediction is interpolated to the ground
truth's 640x480, aligned to it per image by least-squares scale and shift in inverse depth, capped at 10 m, and scored
in depth on every pixel with a measurement, as AbsRel and delta1 averaged over the images.

Neat resizes each image to 686x518 with bicubic resampling and normalizes it, as infer() does, and the score uses the
inverse depth infer() returns.
"""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/accuracy.py

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from calibration import VALIDATION_SPLIT
from model_inputs import subset
from model_inputs.package import model_package
from utils.accuracy_helpers import (
    RunnerQueue,
    log_progress,
    parse_args,
    parse_mpks,
    prefetched,
    resize_align_corners,
    save_report,
)

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import DepthAnythingV2Small
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

DEPTH_DIR = "annotations/depth_test"
DATASET = "nyu-depth-v2-val"
FRAMES = 654
# Ground truth is 16-bit millimetres, 0 where the sensor measured nothing, and NYU depth ends at 10 m.
DEPTH_SCALE = 1000.0
MIN_DEPTH, MAX_DEPTH = 1e-3, 10.0
DELTA = 1.25
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4


def load_dataset(root: Path, limit: int | None) -> tuple[list[Path], int]:
    """Return the official test images to score, a seeded sample when limit is set, and how many there are."""
    available = sorted((root / VALIDATION_SPLIT).glob("rgb_*.jpg"))
    if not available:
        raise SystemExit(f"{root} has no images under {VALIDATION_SPLIT}/")
    if len(available) != FRAMES:
        raise SystemExit(f"expected all {FRAMES} NYU test images, found {len(available)}")

    return subset.sample(available, limit), len(available)


def score(disparity: np.ndarray, depth: np.ndarray) -> tuple[float, float]:
    """AbsRel and delta1 of a relative disparity map against metric depth, after scale-and-shift alignment."""
    if disparity.ndim != 2 or not np.isfinite(disparity).all():
        raise ValueError("expected a finite inverse-depth map")
    prediction = resize_align_corners(np.asarray(disparity, np.float64), *depth.shape)
    valid = (depth > MIN_DEPTH) & (depth <= MAX_DEPTH)
    if not valid.any():
        raise ValueError("ground truth has no valid depth")
    truth = depth[valid].astype(np.float64)
    # Least squares for scale and shift in inverse depth, then depth capped at MAX_DEPTH.
    design = np.stack([prediction[valid], np.ones(truth.size)], axis=1)
    scale, shift = np.linalg.lstsq(design, 1.0 / truth, rcond=None)[0]
    predicted = 1.0 / np.maximum(scale * prediction[valid] + shift, 1.0 / MAX_DEPTH)
    abs_rel = float(np.mean(np.abs(predicted - truth) / truth))
    delta1 = float(np.mean(np.maximum(predicted / truth, truth / predicted) < DELTA))
    return abs_rel, delta1


def read_sample(root: Path, image: Path) -> tuple[np.ndarray, np.ndarray]:
    """One test image as HWC uint8 RGB and its depth in meters."""
    bgr = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"could not decode image: {image}")

    depth_path = root / DEPTH_DIR / image.name.replace("rgb_", "sync_depth_").replace(".jpg", ".png")
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.shape != (480, 640):
        raise ValueError(f"expected a 480x640 uint16 depth PNG: {depth_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth.astype(np.float32) / np.float32(DEPTH_SCALE)


def mean_scores(images: list[Path], predictions: Iterable[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float]:
    """Score each image's (inverse depth, ground truth) in order: mean AbsRel and delta1."""
    totals = np.zeros(2)
    started = time.monotonic()
    count = 0
    # zip stops at the last image without asking for another prediction, so the caller's runner closes afterwards.
    for count, (_, (inverse_depth, depth)) in enumerate(zip(images, predictions), start=1):
        totals += score(inverse_depth, depth)
        log_progress(count, len(images), started)
    if count != len(images):
        raise RuntimeError(f"scored {count} of {len(images)} images")
    abs_rel, delta1 = totals / len(images)
    return float(abs_rel), float(delta1)


def predict(model: DepthAnythingV2Small, root: Path, images: list[Path]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Queue images on the model's configured runner and yield each inverse depth with its ground truth in image order.

    The runner returns results in push order, so each result belongs to the oldest image in flight. Close the
    generator to release the runner when scoring stops early.
    """

    def load_sample(image: Path) -> tuple[Any, np.ndarray]:
        rgb, depth = read_sample(root, image)
        return model.frame_tensor(rgb), depth

    def collect() -> tuple[np.ndarray, np.ndarray]:
        """Return the oldest queued image's inverse depth with its ground truth."""
        tensors, depth = queue.pull()
        return model.inverse_depth(tensors), depth

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_sample, images)) as samples:
            for image, (tensor, depth) in zip(images, samples, strict=True):
                if queue.full:
                    yield collect()
                queue.push(tensor, image.name, depth)

        queue.close_input()
        while queue.in_flight:
            yield collect()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, __doc__, DATASET)
    mpk = parse_mpks(args.mpk)

    images, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("depth_anything_v2_small", {"model": mpk}) as model_package_dir,
        DepthAnythingV2Small(model_package_dir) as model,
        contextlib.closing(predict(model, args.dataset_dir, images)) as predictions,
    ):
        abs_rel, delta1 = mean_scores(images, predictions)

    save_report(
        args.output,
        args.dataset_id,
        {"abs_rel": abs_rel, "delta1": delta1},
        split=VALIDATION_SPLIT,
        evaluated=len(images),
        available=available,
        details={
            "alignment": "per-image least-squares scale and shift in inverse depth",
            "crop": "none; all valid ground-truth pixels",
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
