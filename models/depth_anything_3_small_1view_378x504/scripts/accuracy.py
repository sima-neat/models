r"""Score DA3-Small 378x504's relative depth on the 654 NYU Depth V2 test images with its MPK, aligned per image.

Run from /media/nvme/neat-tests/depth_anything_3_small_1view_378x504 on a DevKit set up as in step 8 of
docs/getting-started.md.

    build=build/depth_anything_3_small_1view_378x504/w8a16
    ~/pyneat/bin/python models/depth_anything_3_small_1view_378x504/scripts/accuracy.py \
        --mpk model=$build/model/depth_anything_3_small_1view_378x504_w8a16_mpk.tar.gz \
        --dataset nyu-depth-v2-default=/media/nvme/datasets/nyu-depth-v2-default \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

The registered archive stores the official test set across val, cal and test; train is excluded. Ground truth is
millimeter PNG. Neat resizes each image to cover 504x378, crops its center and normalizes it, as infer() does, and the
score uses the depth map infer() returns. Only valid Eigen-crop pixels kept by the cover resize and center crop are
scored, using the containing network pixel, after a least-squares scale and shift in inverse depth per image. This
crop-specific relative-depth protocol is not a metric-depth score and not directly comparable to full-image published
results.

Sources: the Eigen crop and AbsRel and delta1 follow Eigen et al. 2014 (https://arxiv.org/abs/1406.2283), and the
least-squares scale and shift in inverse depth follows MiDaS (https://arxiv.org/abs/1907.01341).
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
from model_inputs import subset
from model_inputs.package import model_package
from preprocess import HEIGHT, WIDTH, cover_geometry, decode_image
from utils.accuracy_helpers import RunnerQueue, log_progress, parse_args, prefetched, save_report

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import DepthAnything3Small1view378x504
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

DATASET = "nyu-depth-v2-default"
SPLITS = ("val", "cal", "test")
FRAMES = 654
MIN_DEPTH, MAX_DEPTH = 1e-3, 10.0
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4


def frames(dataset: Path) -> list[Path]:
    paths = sorted(
        (path for split in SPLITS for path in (dataset / split).glob("rgb_*.jpg")),
        key=lambda path: int(path.stem.removeprefix("rgb_")),
    )
    if len(paths) != FRAMES or len({path.name for path in paths}) != FRAMES:
        raise ValueError(f"expected {FRAMES} distinct NYU test images in {SPLITS}, found {len(paths)}")
    return paths


def read_ground_truth(frame: Path) -> np.ndarray:
    path = frame.with_name(frame.stem.replace("rgb_", "sync_depth_", 1) + ".png")
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16 or raw.shape != (480, 640):
        raise ValueError(f"expected a 480x640 uint16 depth PNG: {path}")
    return raw.astype(np.float64) / 1000


def score(depth: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    if depth.shape != (HEIGHT, WIDTH) or not np.isfinite(depth).all() or np.any(depth <= 0):
        raise ValueError("expected a finite, positive depth map at the model resolution")
    if truth.shape != (480, 640):
        raise ValueError("expected NYU's 480x640 ground truth")
    _, (rw, rh), (left, top) = cover_geometry(640, 480)
    crop = np.zeros(truth.shape, dtype=bool)
    crop[45:471, 41:601] = True
    ys, xs = np.nonzero(crop & (truth > MIN_DEPTH) & (truth < MAX_DEPTH) & np.isfinite(truth))
    u = np.floor((xs + 0.5) * (rw / 640) - left).astype(int)
    v = np.floor((ys + 0.5) * (rh / 480) - top).astype(int)
    keep = (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
    meters = truth[ys[keep], xs[keep]]
    if not meters.size:
        raise ValueError("no valid ground-truth pixels inside the retained image")
    disparity = 1 / depth[v[keep], u[keep]].astype(np.float64)
    design = np.stack([disparity, np.ones_like(disparity)], axis=1)
    (scale, shift), *_ = np.linalg.lstsq(design, 1 / meters, rcond=None)
    prediction = 1 / np.maximum(scale * disparity + shift, 1 / MAX_DEPTH)
    ratio = np.maximum(prediction / meters, meters / prediction)
    return {
        "abs_rel": float(np.mean(np.abs(prediction - meters) / meters)),
        "delta1": float(np.mean(ratio < 1.25)),
    }


def depth_output(outputs: list[np.ndarray]) -> np.ndarray:
    if len(outputs) != 2 or any(output.size != HEIGHT * WIDTH for output in outputs):
        raise ValueError(f"expected depth and depth_conf maps, found {[output.shape for output in outputs]}")
    if not all(np.isfinite(output).all() for output in outputs):
        raise ValueError("model outputs contain non-finite values")
    return outputs[0].reshape(HEIGHT, WIDTH)


def read_sample(frame: Path) -> tuple[np.ndarray, np.ndarray]:
    """One test image as HWC uint8 RGB and its ground truth in meters."""
    return decode_image(frame.read_bytes()), read_ground_truth(frame)


def mean_scores(predictions: Iterable[tuple[np.ndarray, np.ndarray]], total: int) -> dict[str, float]:
    """Score each (depth, ground truth) pair in order: mean AbsRel and delta1."""
    rows = []
    started = time.monotonic()
    for count, (depth, truth) in enumerate(predictions, start=1):
        rows.append(score(depth, truth))
        log_progress(count, total, started)
    return {name: float(np.mean([row[name] for row in rows])) for name in ("abs_rel", "delta1")}


def predict(model: DepthAnything3Small1view378x504, images: list[Path]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Queue images on the model's configured runner and yield each depth map with its ground truth in image order.

    The runner returns results in push order, so each result belongs to the oldest image in flight. Close the
    generator to release the runner when scoring stops early.
    """

    def load_sample(frame: Path) -> tuple[Any, np.ndarray]:
        image, truth = read_sample(frame)
        return model.frame_tensor(image), truth

    def collect() -> tuple[np.ndarray, np.ndarray]:
        """Return the oldest queued image's depth map with its ground truth."""
        tensors, truth = queue.pull()
        return model.prediction(tensors).depth, truth

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_sample, images)) as samples:
            for frame, (tensor, truth) in zip(images, samples, strict=True):
                if queue.full:
                    yield collect()
                queue.push(tensor, frame.name, truth)

        queue.close_input()
        while queue.in_flight:
            yield collect()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, __doc__, DATASET)

    available = frames(args.dataset_dir)
    images = subset.sample(available, args.limit)

    with (
        model_package("depth_anything_3_small_1view_378x504", {"model": args.mpk}) as model_package_dir,
        DepthAnything3Small1view378x504(model_package_dir) as model,
        contextlib.closing(predict(model, images)) as predictions,
    ):
        metrics = mean_scores(predictions, len(images))

    save_report(
        args.output,
        args.dataset_id,
        metrics,
        split="+".join(SPLITS),
        evaluated=len(images),
        available=len(available),
        details={
            "alignment": "per-image least-squares scale and shift in inverse depth",
            "crop": "Eigen crop intersected with the retained network field of view",
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
