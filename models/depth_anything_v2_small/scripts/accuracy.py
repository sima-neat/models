r"""Measure Depth Anything V2 Small's relative depth on NYU Depth V2's official test split with its MPK on a board.

Run from /media/nvme/neat-tests/depth_anything_v2_small on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/depth_anything_v2_small/scripts/accuracy.py \
        --mpk model=build/depth_anything_v2_small/w8a8_mixed/model/depth_anything_v2_small_w8a8_mixed_mpk.tar.gz \
        --dataset nyu-depth-v2-val=/media/nvme/datasets/nyu-depth-v2-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

The protocol is the one Depth Anything's NYU-D numbers follow (MiDaS): the prediction is interpolated to the ground
truth's 640x480, aligned to it per image by least-squares scale and shift in inverse depth, capped at 10 m, and scored
in depth on every pixel with a measurement, as AbsRel and delta1 averaged over the images.

Each image gets the input and inverse depth infer() gives, with the preprocessing of calibration.preprocess_image.
"""

# Copied from models/depth_anything_3_small_1view_280x504/scripts/accuracy.py

from __future__ import annotations

import argparse
import contextlib
import json
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import model_report
import numpy as np
from calibration import VALIDATION_SPLIT
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log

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
# Images decode and resize on worker threads while the model runs.
WORKERS = 4
PREFETCH = 8
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4
PULL_TIMEOUT_MS = 120_000


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])
        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))
        while pending:
            yield pending.popleft().result()


def resize_align_corners(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Bilinear resize with align_corners=True, as the authors' inference interpolates the prediction."""
    rows = np.linspace(0, image.shape[0] - 1, height)
    columns = np.linspace(0, image.shape[1] - 1, width)
    top = np.floor(rows).astype(np.int64)
    left = np.floor(columns).astype(np.int64)
    bottom = np.minimum(top + 1, image.shape[0] - 1)
    right = np.minimum(left + 1, image.shape[1] - 1)
    down = (rows - top)[:, None]
    across = (columns - left)[None, :]
    upper = image[top][:, left] * (1 - across) + image[top][:, right] * across
    lower = image[bottom][:, left] * (1 - across) + image[bottom][:, right] * across
    return upper * (1 - down) + lower * down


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
    """One test image as HWC uint8 RGB, decoded as calibration.preprocess_image decodes it, and its depth in meters."""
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
        if count == 1 or count % 100 == 0 or count == len(images):
            log(f"{count}/{len(images)} images, {(time.monotonic() - started) / count * 1000:.0f} ms/image")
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
        return model.image_tensor(rgb), depth

    def collect() -> tuple[np.ndarray, np.ndarray]:
        image, _, depth = in_flight[0]
        sample = runner.pull(PULL_TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for {image.name} within {PULL_TIMEOUT_MS} ms")

        # The runner has finished reading the image tensor once its result arrives.
        in_flight.popleft()
        return model.inverse_depth(sample.tensors), depth

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    in_flight = deque()
    runner = None
    try:
        with contextlib.closing(prefetched(load_sample, images)) as samples:
            for image, (tensor, depth) in zip(images, samples, strict=True):
                if runner is None:
                    runner = model.model.build([tensor], run_options=options)

                if len(in_flight) == QUEUE_DEPTH:
                    yield collect()

                if not runner.push([tensor]):
                    raise RuntimeError(f"the runner rejected {image.name}")
                in_flight.append((image, tensor, depth))

        if runner is not None:
            runner.close_input()
            while in_flight:
                yield collect()
    finally:
        if runner is not None:
            runner.close()


def parse_mpks(values: list[str]) -> Path:
    mpks = [value.split("=", 1) for value in values]
    if len(mpks) != 1 or len(mpks[0]) != 2 or mpks[0][0] != "model" or not mpks[0][1]:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks[0][1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)
    dataset_id, dataset_dir = args.dataset.split("=", 1)
    if dataset_id != DATASET:
        parser.error(f"--dataset must name {DATASET}")
    root = Path(dataset_dir)

    available = sorted((root / VALIDATION_SPLIT).glob("rgb_*.jpg"))
    if not available:
        raise SystemExit(f"{root} has no images under {VALIDATION_SPLIT}/")
    if len(available) != FRAMES:
        parser.error(f"expected all {FRAMES} NYU test images, found {len(available)}")
    images = subset.sample(available, args.limit)

    with (
        model_package("depth_anything_v2_small", {"model": parse_mpks(args.mpk)}) as model_package_dir,
        DepthAnythingV2Small(model_package_dir) as model,
        contextlib.closing(predict(model, root, images)) as predictions,
    ):
        abs_rel, delta1 = mean_scores(images, predictions)

    report = model_report.from_accuracy(
        {
            dataset_id: {
                "metrics": {"abs_rel": abs_rel, "delta1": delta1},
                "split": VALIDATION_SPLIT,
                "evaluated_samples": len(images),
                "available_samples": len(available),
                "details": {
                    "alignment": "per-image least-squares scale and shift in inverse depth",
                    "crop": "none; all valid ground-truth pixels",
                },
            },
        }
    )
    report.save(args.output)
    measured = report.document["datasets"][dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
