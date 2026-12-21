"""Score DA3-Small 378x504's relative depth on the 654 NYU Depth V2 test images on a DevKit.

See docs/getting-started.md for DevKit setup. Scores valid Eigen-crop pixels kept by the 504x378 cover resize and
center crop across val, cal, and test (train excluded) after per-image least-squares scale-and-shift alignment in
inverse depth (Eigen et al. 2014; MiDaS).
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
from model_report.accuracy import (
    RunnerQueue,
    log_progress,
    parse_accuracy_args,
    parse_mpk,
    prefetched,
    save_accuracy_report,
)
from preprocess import HEIGHT, WIDTH, cover_geometry, decode_image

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
    """Return HWC uint8 RGB image and ground-truth depth in meters."""
    return decode_image(frame.read_bytes()), read_ground_truth(frame)


def mean_scores(predictions: Iterable[tuple[np.ndarray, np.ndarray]], total: int) -> dict[str, float]:
    rows = []
    started = time.monotonic()
    for count, (depth, truth) in enumerate(predictions, start=1):
        rows.append(score(depth, truth))
        log_progress(count, total, started, every=100)
    return {name: float(np.mean([row[name] for row in rows])) for name in ("abs_rel", "delta1")}


def predict(model: DepthAnything3Small1view378x504, images: list[Path]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    def load_sample(frame: Path) -> tuple[Any, np.ndarray]:
        image, truth = read_sample(frame)
        return model.frame_tensor(image), truth

    def collect() -> tuple[np.ndarray, np.ndarray]:
        (_, truth), sample = queue.pull()
        return model.prediction(sample.tensors).depth, truth

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_sample, images)) as samples:
            for frame, (tensor, truth) in zip(images, samples, strict=True):
                if queue.full:
                    yield collect()
                queue.push(tensor, (frame.name, truth))

        queue.close_input()
        while queue.in_flight:
            yield collect()


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    if args.dataset_id != DATASET:
        raise SystemExit(f"--dataset must name {DATASET}")

    mpk = parse_mpk(args.mpk)
    available = frames(args.dataset_dir)
    images = subset.sample(available, args.limit)

    with (
        model_package("depth_anything_3_small_1view_378x504", {"model": mpk}) as model_package_dir,
        DepthAnything3Small1view378x504(model_package_dir) as model,
        contextlib.closing(predict(model, images)) as predictions,
    ):
        metrics = mean_scores(predictions, len(images))

    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split="+".join(SPLITS),
        evaluated_samples=len(images),
        available_samples=len(available),
        details={
            "alignment": "per-image least-squares scale and shift in inverse depth",
            "crop": "Eigen crop intersected with the retained network field of view",
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
