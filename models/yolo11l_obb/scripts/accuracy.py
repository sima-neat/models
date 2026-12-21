r"""Measure YOLO11l-obb DOTA-v1.0 oriented-box mAP with its MPK on a Modalix board.

Set up the DevKit as in step 8 of docs/getting-started.md, then run from /media/nvme/neat-tests/yolo11l_obb:

    ~/pyneat/bin/python models/yolo11l_obb/scripts/accuracy.py \
        --mpk model=build/yolo11l_obb/w8a8/model/yolo11l_obb_w8a8_mpk.tar.gz \
        --dataset dota-v1-0-val=/media/nvme/datasets/dota-v1-0-val \
        --output results/accuracy

It writes results/accuracy/model-report.json.

Evaluation protocol, after Ultralytics oriented-box detection (https://docs.ultralytics.com/tasks/obb/) and DOTA
Task 1 as the DOTA devkit scores it (https://github.com/CAPTAIN-WHU/DOTA_devkit):

- Split: DOTA-v1.0 val, one whole image per sample, drawn by `subset.sample` when `--limit` is set.
- Transforms: decode to RGB ignoring EXIF orientation, as the labels do. Each image is cut into Ultralytics'
  1024x1024 windows overlapping by 200 pixels. Neat letterboxes each window with fill 114 and scales pixels to [0, 1].
- Decoding: Neat decodes each window's DFL heads. It keeps the best class of each cell when it scores above 0.01, runs
  Fast-NMS on probabilistic IoU at 0.7 within each class, then keeps the best 300. The boxes are mapped to original
  image pixels, and the windows are merged class by class with Fast-NMS on probabilistic IoU at 0.3.
- Metrics: per-class VOC 2007 11-point AP on polygon IoU, ignoring difficult objects, averaged over the classes with
  labelled objects. dota_obb_map50 is DOTA Task 1 mAP at IoU 0.5.
- Deviations: Ultralytics' validation keeps every class of a cell that scores above 0.01, not only the best one.
  dota_obb_map averages the same AP over IoU 0.50 to 0.95, which DOTA Task 1 does not report.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import model_report
import numpy as np
import shapely
from calibration import decode_image
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log

# Host scoring can load without the DevKit runtime.
try:
    from inference import OrientedDetections, Yolo11lObb
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

IMAGES = "val/images"
LABELS = "val/labelTxt"
VAL_IMAGES = 458
# DOTA-v1.0 classes in the checkpoint's class order, spelled as in the label files. Same as inference.CLASSES.
CLASSES = (
    "plane ship storage-tank baseball-diamond tennis-court basketball-court ground-track-field harbor "
    "bridge large-vehicle small-vehicle helicopter roundabout soccer-ball-field swimming-pool"
).split()
# DOTA Task 1 counts a detection as correct when its polygon IoU exceeds 0.5; dota_obb_map averages the same AP
# over IoU thresholds 0.50 to 0.95 in steps of 0.05.
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
METRICS = ("dota_obb_map50", "dota_obb_map")
# Images decode on worker threads while the MPK runs; OpenCV releases the GIL while it decodes. A decoded DOTA
# image can exceed 150 MB, which bounds the prefetch.
WORKERS = 4
PREFETCH = 4


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])
        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))
        while pending:
            yield pending.popleft().result()


def ground_truth(content: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the (n, 4, 2) polygons, class indices and difficult flags of a DOTA label file.

    Lines with fewer than nine fields, such as the imagesource and gsd header, are skipped as the DOTA devkit does.
    """
    rows = [line.split() for line in content.decode().splitlines()]
    rows = [row for row in rows if len(row) >= 9]
    polygons = np.asarray([row[:8] for row in rows], dtype=np.float64).reshape(-1, 4, 2)
    labels = np.asarray([CLASSES.index(row[8]) for row in rows], dtype=np.int64)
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
    order = np.lexsort((pair_labelled, -iou, pair_found))
    pair_found, pair_labelled, iou = pair_found[order], pair_labelled[order], iou[order]
    first = np.unique(pair_found, return_index=True)[1]
    best[pair_found[first]], index[pair_found[first]] = iou[first], pair_labelled[first]
    return best, index


def voc07_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """VOC 2007 11-point AP, as DOTA Task 1 scores: the mean best precision at recall 0, 0.1, ..., 1 or more."""
    points = [precision[recall >= t].max() if (recall >= t).any() else 0.0 for t in np.arange(0.0, 1.1, 0.1)]
    return float(np.mean(points))


def class_ap(best: np.ndarray, truth: np.ndarray, truth_difficult: np.ndarray, positives: int, threshold: float):
    """DOTA Task 1 AP of one class at one IoU threshold from its detections in descending score order.

    A detection is correct when its best truth is above threshold, not difficult and not already found; it is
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


def score(detections: dict[str, OrientedDetections], label_dir: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Return dota_obb_map50 and dota_obb_map over the classes with labelled objects, and each class's AP50."""
    found = {label: [] for label in range(len(CLASSES))}
    difficult_flags, positives, offset = [], np.zeros(len(CLASSES), dtype=np.int64), 0
    for name, predicted in detections.items():
        polygons, labels, difficult = ground_truth((label_dir / f"{Path(name).stem}.txt").read_bytes())
        difficult_flags.append(difficult)
        positives += np.bincount(labels[~difficult], minlength=len(CLASSES))
        for label in range(len(CLASSES)):
            chosen, class_truths = predicted.class_ids == label, np.flatnonzero(labels == label)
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
    metrics = {"dota_obb_map50": float(table[scored, 0].mean()), "dota_obb_map": float(table[scored].mean())}
    return metrics, {CLASSES[label]: round(float(table[label, 0]), 4) for label in scored}


def select_images(dataset: Path, limit: int | None) -> tuple[list[str], int]:
    """Return the val image names to score, in sample order, and the number available."""
    available = sorted(path.name for path in (dataset / IMAGES).glob("*.jpg"))
    if len(available) != VAL_IMAGES:
        raise SystemExit(f"expected {VAL_IMAGES} DOTA-v1.0 val images, found {len(available)}")

    return subset.sample(available, limit), len(available)


def parse_mpks(values: list[str]) -> Path:
    mpks = dict(value.split("=", 1) for value in values)
    if set(mpks) != {"model"}:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks["model"])


def predict(model: Yolo11lObb, image_dir: Path, names: list[str]) -> tuple[dict[str, OrientedDetections], int, float]:
    """Collect each image's merged detections in sample order, count its windows, and time the loop, including
    image loading.

    Each image runs through infer(), which cuts, runs and merges its windows. Queuing windows here would copy the
    window offsets and the merge that infer() owns, so only image decoding runs ahead.
    """

    def load_image(name: str) -> np.ndarray:
        return decode_image((image_dir / name).read_bytes())

    detections: dict[str, OrientedDetections] = {}
    tiles = 0
    total = len(names)

    started = time.monotonic()
    with contextlib.closing(prefetched(load_image, names)) as images:
        for count, (name, image) in enumerate(zip(names, images, strict=True), start=1):
            detections[name] = model.infer(image)

            height, width = image.shape[:2]
            tiles += len(model.tile_windows(width, height))

            if count == 1 or count % 50 == 0 or count == total:
                ms_per_tile = (time.monotonic() - started) * 1000 / tiles
                log(f"{count}/{total} images, {tiles} tiles, {ms_per_tile:.0f} ms/tile")

    elapsed = time.monotonic() - started

    if not any(len(predicted.scores) for predicted in detections.values()):
        raise SystemExit("the model produced no detections")

    return detections, tiles, elapsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="dota-v1-0-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)
    dataset_id, dataset_dir = args.dataset.split("=", 1)
    dataset = Path(dataset_dir)
    mpk = parse_mpks(args.mpk)

    image_dir = dataset / IMAGES
    names, available = select_images(dataset, args.limit)

    with model_package("yolo11l_obb", {"model": mpk}) as model_package_dir, Yolo11lObb(model_package_dir) as model:
        detections, tiles, inference_seconds = predict(model, image_dir, names)

    started = time.monotonic()
    metrics, class_ap50 = score(detections, dataset / LABELS)
    scoring_seconds = time.monotonic() - started

    report = model_report.from_accuracy(
        {
            dataset_id: {
                "metrics": {name: metrics[name] for name in METRICS},
                "split": "val",
                "evaluated_samples": len(names),
                "available_samples": available,
                "details": {
                    "tiles": tiles,
                    "detections": sum(len(predicted.scores) for predicted in detections.values()),
                    "class_ap50": class_ap50,
                    "inference_seconds": round(inference_seconds, 1),
                    "scoring_seconds": round(scoring_seconds, 1),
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
