"""Measure YOLO11l-obb DOTA-v1.0 oriented-box mAP on a Modalix board. See docs/getting-started.md for setup.

Evaluation protocol, after Ultralytics OBB (https://docs.ultralytics.com/tasks/obb/) and DOTA Task 1
(https://github.com/CAPTAIN-WHU/DOTA_devkit):
- Split: DOTA-v1.0 val, one whole image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB ignoring EXIF orientation, cut into Ultralytics' 1024x1024 windows overlapping by
  200 pixels, letterbox with fill 114 (in Neat on INT8, on CPU on BF16), and scale to [0, 1] in Neat.
- Decoding: Neat decodes each window's DFL heads, keeps the best class per cell scoring above 0.01, runs
  class-wise Fast-NMS on probabilistic IoU at 0.7, keeps the best 300, maps boxes to image pixels, and merges
  windows class by class with Fast-NMS on probabilistic IoU at 0.3.
- Metrics: per-class VOC 2007 11-point AP on polygon IoU, ignoring difficult objects, averaged over labelled
  classes. dota_obb_map50 is DOTA Task 1 mAP at IoU 0.5.
- Deviations: Ultralytics' validation keeps every class per cell scoring above 0.01, not only the best one.
  dota_obb_map averages the same AP over IoU 0.50 to 0.95, which DOTA Task 1 does not report.
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import numpy as np
from calibration import IMAGE_SIZE, decode_image, tile_windows
from inference import CLASSES, OrientedDetections, Yolo11lObb
from model_inputs import subset
from model_inputs.package import model_package
from model_report.accuracy import RunnerQueue, parse_accuracy_args, parse_mpk, prefetched, save_accuracy_report
from utils.accuracy_helpers import (
    Window,
    best_overlaps,
    ground_truth,
    log_progress,
    merge,
    window_image,
)

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

IMAGES = "val/images"
LABELS = "val/labelTxt"
VAL_IMAGES = 458
# DOTA Task 1 counts a detection as correct when its polygon IoU exceeds 0.5. dota_obb_map averages the same AP
# over IoU thresholds 0.50 to 0.95 in steps of 0.05.
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
METRICS = ("dota_obb_map50", "dota_obb_map")
# Windows in flight at once, the depth YOLO26n's accuracy.py uses.
QUEUE_DEPTH = 4
# A decoded DOTA image can exceed 150 MB, which bounds the prefetch.
PREFETCH = 4


def load_dataset(dataset: Path, limit: int | None) -> tuple[list[str], int]:
    available = sorted(path.name for path in (dataset / IMAGES).glob("*.jpg"))
    if len(available) != VAL_IMAGES:
        raise SystemExit(f"expected {VAL_IMAGES} DOTA-v1.0 val images, found {len(available)}")

    return subset.sample(available, limit), len(available)


def predict(model: Yolo11lObb, image_dir: Path, names: list[str]) -> tuple[dict[str, OrientedDetections], int, float]:
    """Return merged detections per image in sample order, window count, and end-to-end loop seconds."""

    def load_image(name: str) -> np.ndarray:
        return decode_image((image_dir / name).read_bytes())

    def collect() -> None:
        nonlocal tiles
        window, sample = queue.pull()
        found = model.detections(sample.tensors, width=window.size[0], height=window.size[1])

        # detections() returns boxes in tile pixels.
        rows = np.column_stack([found.boxes, found.scores, found.class_ids])
        rows[:, :2] += window.origin
        window_rows.append(rows)
        tiles += 1

        if window.last:
            detections[window.image] = merge_windows(window_rows)
            window_rows.clear()
            log_progress(len(detections), len(names), tiles, started)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    detections: dict[str, OrientedDetections] = {}
    window_rows: list[np.ndarray] = []
    tiles = 0

    started = time.monotonic()
    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_image, names, prefetch=PREFETCH)) as images:
            for name, image in zip(names, images, strict=True):
                height, width = image.shape[:2]
                windows = tile_windows(width, height)

                for window in windows:
                    tile, origin = window_image(image, window)
                    tensor = model.frame_tensor(tile)
                    if queue.full:
                        collect()
                    queue.push(tensor, Window(name, origin, (tile.shape[1], tile.shape[0]), last=window == windows[-1]))

        queue.close_input()
        while queue.in_flight:
            collect()

        elapsed = time.monotonic() - started

    if not any(len(predicted.scores) for predicted in detections.values()):
        raise SystemExit("the model produced no detections")

    return detections, tiles, elapsed


def merge_windows(window_rows: list[np.ndarray]) -> OrientedDetections:
    """Merge one image's [x, y, w, h, angle, score, class] rows across windows in image pixels."""
    merged = merge(np.concatenate(window_rows))
    boxes = merged[:, :5]

    return OrientedDetections(
        boxes=boxes, corners=Yolo11lObb.corners(boxes), scores=merged[:, 5], class_ids=merged[:, 6].astype(np.int64)
    )


def evaluate(
    detections: dict[str, OrientedDetections], label_dir: Path
) -> tuple[dict[str, float], dict[str, float], float]:
    started = time.monotonic()
    metrics, class_ap50 = score(detections, label_dir)
    scoring_seconds = time.monotonic() - started

    return metrics, class_ap50, scoring_seconds


def score(detections: dict[str, OrientedDetections], label_dir: Path) -> tuple[dict[str, float], dict[str, float]]:
    found = {label: [] for label in range(len(CLASSES))}
    difficult_flags = []
    positives = np.zeros(len(CLASSES), dtype=np.int64)
    # Truths are numbered across images, so each match names one labelled object of the whole split.
    offset = 0

    for name, predicted in detections.items():
        polygons, labels, difficult = ground_truth((label_dir / f"{Path(name).stem}.txt").read_bytes(), CLASSES)
        difficult_flags.append(difficult)
        positives += np.bincount(labels[~difficult], minlength=len(CLASSES))

        for label in range(len(CLASSES)):
            chosen = predicted.class_ids == label
            class_truths = np.flatnonzero(labels == label)
            best, index = best_overlaps(predicted.corners[chosen], polygons[class_truths])

            truth = np.full(len(best), -1)
            truth[index >= 0] = class_truths[index[index >= 0]] + offset
            found[label].append(np.column_stack([predicted.scores[chosen], best, truth]))

        offset += len(labels)

    truth_difficult = np.concatenate(difficult_flags)
    table = np.zeros((len(CLASSES), len(IOU_THRESHOLDS)))
    scored = [label for label in range(len(CLASSES)) if positives[label]]
    for label in scored:
        rows = np.concatenate(found[label])
        rows = rows[np.argsort(-rows[:, 0], kind="stable")]
        best, truth = rows[:, 1], rows[:, 2].astype(np.int64)
        table[label] = [class_ap(best, truth, truth_difficult, positives[label], t) for t in IOU_THRESHOLDS]

    # The first threshold is 0.5, so the first column holds each class's AP50.
    means = (table[scored, 0].mean(), table[scored].mean())
    metrics = {name: float(value) for name, value in zip(METRICS, means, strict=True)}
    class_ap50 = {CLASSES[label]: round(float(table[label, 0]), 4) for label in scored}

    return metrics, class_ap50


def class_ap(best: np.ndarray, truth: np.ndarray, truth_difficult: np.ndarray, positives: int, threshold: float):
    """DOTA Task 1 AP for one class at one IoU threshold from detections in descending score order."""
    above = best > threshold
    difficult = np.zeros_like(above)
    difficult[above] = truth_difficult[truth[above]]

    # Matches to difficult truths are ignored as neither hits nor false positives.
    counted = np.flatnonzero(above & ~difficult)
    correct = np.zeros_like(above)
    correct[counted[np.unique(truth[counted], return_index=True)[1]]] = True
    wrong = ~correct & ~(above & difficult)
    hits, misses = np.cumsum(correct), np.cumsum(wrong)

    return voc07_ap(hits / positives, hits / np.maximum(hits + misses, np.finfo(np.float64).eps))


def voc07_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """VOC 2007 11-point AP: mean best precision at recall 0.0, 0.1, ..., 1.0."""
    points = [precision[recall >= t].max() if (recall >= t).any() else 0.0 for t in np.arange(0.0, 1.1, 0.1)]
    return float(np.mean(points))


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpk = parse_mpk(args.mpk)

    names, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("yolo11l_obb", {"model": mpk}) as model_package_dir,
        Yolo11lObb(model_package_dir, max_frame_width=IMAGE_SIZE, max_frame_height=IMAGE_SIZE) as model,
    ):
        detections, tiles, inference_seconds = predict(model, args.dataset_dir / IMAGES, names)

    metrics, class_ap50, scoring_seconds = evaluate(detections, args.dataset_dir / LABELS)

    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split="val",
        evaluated_samples=len(names),
        available_samples=available,
        details={
            "tiles": tiles,
            "detections": sum(len(predicted.scores) for predicted in detections.values()),
            "class_ap50": class_ap50,
            "inference_seconds": round(inference_seconds, 1),
            "scoring_seconds": round(scoring_seconds, 1),
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
