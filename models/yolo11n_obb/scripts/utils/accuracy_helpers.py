"""Provide accuracy.py with DOTA's command line, window crop and merge, label and polygon overlap helpers, the runner
queue, image prefetch, progress and the report.

baseline_accuracy.py cuts, merges and loads images with the same functions on a host, so this module imports no PyNeat.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import model_report
import numpy as np
import shapely
from calibration import FILL, IMAGE_SIZE
from model_report import log

# Images decode on worker threads while the MPK runs. OpenCV releases the GIL while it decodes.
WORKERS = 4
# A decoded DOTA image can exceed 150 MB, which bounds the prefetch.
PREFETCH = 4
PULL_TIMEOUT_MS = 120_000

# Ultralytics merges the windows of an image with Fast-NMS on probabilistic IoU at 0.3, one class at a time.
MERGE_IOU = 0.3
# Fast-NMS compares at most this many boxes at a time against every higher-scoring box, to bound memory.
MERGE_BLOCK = 256


class Window(NamedTuple):
    """One queued window of a DOTA image.

    Attributes:
        image: File name of the image.
        origin: Image position (x, y) of the top-left pixel of the window's tile.
        size: Tile (width, height) passed to frame_tensor().
        last: Whether it is the image's last window.
    """

    image: str
    origin: tuple[int, int]
    size: tuple[int, int]
    last: bool


class RunnerQueue:
    """Queues windows on the model's runner and pairs each result with the window it belongs to.

    The runner returns results in push order, so each result belongs to the oldest window in flight. The first push
    builds the runner, and leaving the `with` block closes it.
    """

    def __init__(self, model: Any, options: Any) -> None:
        self.model = model
        self.options = options
        self.in_flight: deque[tuple[Any, Any]] = deque()
        self._runner: Any | None = None

    def __enter__(self) -> RunnerQueue:
        return self

    def __exit__(self, *_: object) -> None:
        if self._runner is not None:
            self._runner.close()

    @property
    def full(self) -> bool:
        return len(self.in_flight) == self.options.queue_depth

    def push(self, tensor: Any, window: Any) -> None:
        if self._runner is None:
            self._runner = self.model.build([tensor], run_options=self.options)

        if not self._runner.push([tensor]):
            raise RuntimeError(f"the runner rejected {window}")
        self.in_flight.append((window, tensor))

    def pull(self) -> tuple[Any, Any]:
        """Return the oldest window and its result."""
        # Keep the window's tensor until its result arrives. The runner may still read it.
        sample = self._runner.pull(PULL_TIMEOUT_MS)
        window, _ = self.in_flight.popleft()
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for {window} within {PULL_TIMEOUT_MS} ms")

        return window, sample

    def close_input(self) -> None:
        if self._runner is not None:
            self._runner.close_input()


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


def window_image(image_rgb: np.ndarray, window: tuple[int, int, int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """Cut one window for the model.

    Returns:
        An owned HWC uint8 RGB tile of at most 1024x1024, and the (x, y) image position of its top-left pixel. The
        crop ends at the image edge. A crop shorter than 1024 on both sides comes centered on a gray square.
    """
    x0, y0, x1, y1 = window
    crop = image_rgb[y0:y1, x0:x1]
    height, width = crop.shape[:2]
    side = max(height, width)
    if side == IMAGE_SIZE:
        return crop.copy(), (x0, y0)

    # Rotated boxes need one scale for both sides. Neat scales this crop up, and only a square avoids rounding.
    left, top = (side - width) // 2, (side - height) // 2
    right, bottom = side - width - left, side - height - top
    tile = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(FILL, FILL, FILL))

    return tile, (x0 - left, y0 - top)


def merge(detections: np.ndarray) -> np.ndarray:
    """Merge an image's window detections class by class, as Ultralytics' DOTA merge does with a class offset."""
    return detections[class_nms(detections[:, :5], detections[:, 5], detections[:, 6], MERGE_IOU)]


def class_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
    """Return the indices Fast-NMS keeps within each class, in ascending class order, best score first.

    Ultralytics offsets each class by 7680 px so one Fast-NMS never suppresses across classes. probiou between
    boxes that far apart is about 0, so running Fast-NMS one class at a time keeps the same boxes.
    """
    kept = [np.zeros(0, dtype=np.int64)]
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        kept.append(members[_fast_nms(boxes[members], scores[members], threshold)])

    return np.concatenate(kept)


def _fast_nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    """Return the indices Ultralytics' Fast-NMS keeps, highest score first.

    A box is dropped when any higher-scoring box overlaps it by threshold or more, even one that is dropped
    itself.
    """
    order = np.argsort(-scores, kind="stable")
    boxes = boxes[order]
    keep = np.ones(len(boxes), dtype=bool)
    for start in range(0, len(boxes), MERGE_BLOCK):
        stop = min(start + MERGE_BLOCK, len(boxes))
        higher = np.arange(stop)[:, None] < np.arange(start, stop)
        keep[start:stop] = ~((_probiou(boxes[:stop], boxes[start:stop]) >= threshold) & higher).any(axis=0)

    return order[keep]


def _covariance(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a, b, c of each box's Gaussian covariance [[a, c], [c, b]], as Ultralytics' probiou models a box."""
    a, b = boxes[:, 2] ** 2 / 12, boxes[:, 3] ** 2 / 12
    cos, sin = np.cos(boxes[:, 4]), np.sin(boxes[:, 4])
    return a * cos**2 + b * sin**2, a * sin**2 + b * cos**2, (a - b) * cos * sin


def _probiou(first: np.ndarray, second: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Ultralytics' batch_probiou between xywhr boxes: one minus the Hellinger distance of their Gaussians."""
    x1, y1 = first[:, :1], first[:, 1:2]
    x2, y2 = second[:, 0], second[:, 1]
    a1, b1, c1 = (value[:, None] for value in _covariance(first))
    a2, b2, c2 = _covariance(second)
    a, b, c = a1 + a2, b1 + b2, c1 + c2
    t1 = (a * (y1 - y2) ** 2 + b * (x1 - x2) ** 2) / (a * b - c**2 + eps) * 0.25
    t2 = (c * (x2 - x1) * (y1 - y2)) / (a * b - c**2 + eps) * 0.5
    spread = np.sqrt(np.clip(a1 * b1 - c1**2, 0, None) * np.clip(a2 * b2 - c2**2, 0, None))
    t3 = np.log((a * b - c**2) / (4 * spread + eps) + eps) * 0.5
    distance = np.clip(t1 + t2 + t3, eps, 100.0)
    return 1 - np.sqrt(1 - np.exp(-distance) + eps)


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="dota-v1-0-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def ground_truth(content: bytes, classes: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the (n, 4, 2) polygons, class indices and difficult flags of a DOTA label file.

    Lines with fewer than nine fields, such as the imagesource and gsd header, are skipped as the DOTA devkit does.
    """
    rows = [line.split() for line in content.decode().splitlines()]
    rows = [row for row in rows if len(row) >= 9]

    polygons = np.asarray([row[:8] for row in rows], dtype=np.float64).reshape(-1, 4, 2)
    labels = np.asarray([classes.index(row[8]) for row in rows], dtype=np.int64)
    difficult = np.asarray([len(row) > 9 and int(row[9]) != 0 for row in rows], dtype=bool)

    return polygons, labels, difficult


def best_overlaps(detections: np.ndarray, truths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each detection polygon's best polygon IoU with a truth polygon and that truth's index.

    Ties go to the first truth, as np.argmax does in the DOTA devkit. A detection overlapping no truth gets IoU 0
    and index -1.
    """
    best, index = np.zeros(len(detections)), np.full(len(detections), -1)
    if not len(detections) or not len(truths):
        return best, index

    found = shapely.make_valid(shapely.polygons(detections))
    labelled = shapely.make_valid(shapely.polygons(truths))
    pair_found, pair_labelled = shapely.STRtree(labelled).query(found, predicate="intersects")

    overlap = shapely.area(shapely.intersection(found[pair_found], labelled[pair_labelled]))
    union = shapely.area(found)[pair_found] + shapely.area(labelled)[pair_labelled] - overlap
    iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)

    # Each detection's best pair comes first, the lowest truth index first among equals.
    order = np.lexsort((pair_labelled, -iou, pair_found))
    pair_found, pair_labelled, iou = pair_found[order], pair_labelled[order], iou[order]
    first = np.unique(pair_found, return_index=True)[1]
    best[pair_found[first]], index[pair_found[first]] = iou[first], pair_labelled[first]

    return best, index


def log_progress(count: int, total: int, tiles: int, started: float) -> None:
    if count == 1 or count % 50 == 0 or count == total:
        ms_per_tile = (time.monotonic() - started) * 1000 / tiles
        log(f"{count}/{total} images, {tiles} tiles, {ms_per_tile:.0f} ms/tile")


def save_report(
    args: argparse.Namespace,
    metrics: dict[str, float],
    *,
    split: str,
    evaluated_samples: int,
    available_samples: int,
    tiles: int,
    detections: int,
    class_ap50: dict[str, float],
    inference_seconds: float,
    scoring_seconds: float,
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": metrics,
                "split": split,
                "evaluated_samples": evaluated_samples,
                "available_samples": available_samples,
                "details": {
                    "tiles": tiles,
                    "detections": detections,
                    "class_ap50": class_ap50,
                    "inference_seconds": round(inference_seconds, 1),
                    "scoring_seconds": round(scoring_seconds, 1),
                },
            }
        }
    )
    report.save(args.output)

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    rounded = {name: round(value, 4) for name, value in measured.items()}
    print(json.dumps(rounded))
