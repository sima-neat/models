r"""Measure YOLO11s-obb DOTA-v1.0 oriented-box mAP with its MPK on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/yolo11s_obb:

    ~/pyneat/bin/python models/yolo11s_obb/scripts/accuracy.py \
        --mpk model=build/yolo11s_obb/w8a8/model/yolo11s_obb_w8a8_mpk.tar.gz \
        --dataset dota-v1-0-val=/media/nvme/datasets/dota-v1-0-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Evaluation protocol, after Ultralytics oriented-box detection (https://docs.ultralytics.com/tasks/obb/) and DOTA
Task 1 as the DOTA devkit scores it (https://github.com/CAPTAIN-WHU/DOTA_devkit):

- Split: DOTA-v1.0 val, one whole image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB ignoring EXIF orientation, as the labels do. Each image is cut into Ultralytics'
  1024x1024 windows overlapping by 200 pixels. Each window is letterboxed to 1024x1024 with fill 114 (through Neat on
  INT8 builds and on the CPU on BF16 builds) and scaled to [0, 1] by Neat.
- Decoding: Neat decodes each window's DFL heads. It keeps the best class of each cell when it scores above 0.01, runs
  Fast-NMS on probabilistic IoU at 0.7 within each class, then keeps the best 300. The boxes are mapped to original
  image pixels, and the windows are merged class by class with Fast-NMS on probabilistic IoU at 0.3.
- Metrics: per-class VOC 2007 11-point AP on polygon IoU, ignoring difficult objects, averaged over the classes with
  labelled objects. dota_obb_map50 is DOTA Task 1 mAP at IoU 0.5.
- Deviations: Ultralytics' validation keeps every class of a cell that scores above 0.01, not only the best one.
  dota_obb_map averages the same AP over IoU 0.50 to 0.95, which DOTA Task 1 does not report.
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path

import numpy as np
from calibration import IMAGE_SIZE, decode_image, tile_windows
from inference import CLASSES, OrientedDetections, Yolo11sObb
from model_inputs import subset
from model_inputs.package import model_package
from utils.accuracy_helpers import (
    RunnerQueue,
    Window,
    best_overlaps,
    ground_truth,
    log_progress,
    merge,
    parse_args,
    parse_mpks,
    prefetched,
    save_report,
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


def load_dataset(dataset: Path, limit: int | None) -> tuple[list[str], int]:
    """Return the val image names to score, in sample order, and the number available."""
    available = sorted(path.name for path in (dataset / IMAGES).glob("*.jpg"))
    if len(available) != VAL_IMAGES:
        raise SystemExit(f"expected {VAL_IMAGES} DOTA-v1.0 val images, found {len(available)}")

    return subset.sample(available, limit), len(available)


def predict(model: Yolo11sObb, image_dir: Path, names: list[str]) -> tuple[dict[str, OrientedDetections], int, float]:
    """Return each image's merged detections in sample order, the number of windows, and the seconds the loop took.

    The timed loop includes image loading, runner startup, inference, decoding and the merge.
    """

    def load_image(name: str) -> np.ndarray:
        return decode_image((image_dir / name).read_bytes())

    def collect() -> None:
        """Move the oldest queued window's boxes into its image, and merge the image after its last window."""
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
        with contextlib.closing(prefetched(load_image, names)) as images:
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
    """Merge one image's [x, y, w, h, angle, score, class] rows, one array per window, all in image pixels."""
    merged = merge(np.concatenate(window_rows))
    boxes = merged[:, :5]

    return OrientedDetections(
        boxes=boxes, corners=Yolo11sObb.corners(boxes), scores=merged[:, 5], class_ids=merged[:, 6].astype(np.int64)
    )


def evaluate(
    detections: dict[str, OrientedDetections], label_dir: Path
) -> tuple[dict[str, float], dict[str, float], float]:
    """Return the metrics and each class's AP50 over every sampled image, and the seconds scoring took."""
    started = time.monotonic()
    metrics, class_ap50 = score(detections, label_dir)
    scoring_seconds = time.monotonic() - started

    return metrics, class_ap50, scoring_seconds


def score(detections: dict[str, OrientedDetections], label_dir: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Return dota_obb_map50 and dota_obb_map over the classes with labelled objects, and each class's AP50."""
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
    """DOTA Task 1 AP of one class at one IoU threshold from its detections in descending score order.

    A detection is correct when its best truth is above threshold, not difficult and not already found. It is
    ignored when that truth is difficult, and wrong otherwise.
    """
    above = best > threshold
    difficult = np.zeros_like(above)
    difficult[above] = truth_difficult[truth[above]]

    counted = np.flatnonzero(above & ~difficult)
    correct = np.zeros_like(above)
    correct[counted[np.unique(truth[counted], return_index=True)[1]]] = True
    wrong = ~correct & ~(above & difficult)
    hits, misses = np.cumsum(correct), np.cumsum(wrong)

    return voc07_ap(hits / positives, hits / np.maximum(hits + misses, np.finfo(np.float64).eps))


def voc07_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """VOC 2007 11-point AP, as DOTA Task 1 scores: the mean best precision at recall 0, 0.1, ..., 1 or more."""
    points = [precision[recall >= t].max() if (recall >= t).any() else 0.0 for t in np.arange(0.0, 1.1, 0.1)]
    return float(np.mean(points))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, __doc__)
    mpk = parse_mpks(args.mpk)

    names, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("yolo11s_obb", {"model": mpk}) as model_package_dir,
        Yolo11sObb(model_package_dir, max_frame_width=IMAGE_SIZE, max_frame_height=IMAGE_SIZE) as model,
    ):
        detections, tiles, inference_seconds = predict(model, args.dataset_dir / IMAGES, names)

    metrics, class_ap50, scoring_seconds = evaluate(detections, args.dataset_dir / LABELS)

    save_report(
        args,
        metrics,
        split="val",
        evaluated_samples=len(names),
        available_samples=available,
        tiles=tiles,
        detections=sum(len(predicted.scores) for predicted in detections.values()),
        class_ap50=class_ap50,
        inference_seconds=inference_seconds,
        scoring_seconds=scoring_seconds,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
