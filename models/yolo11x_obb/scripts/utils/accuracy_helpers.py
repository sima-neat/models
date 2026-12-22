"""Provide accuracy.py and baseline_accuracy.py with DOTA windowing, Fast-NMS merge, overlap, and progress helpers."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import NamedTuple

import cv2
import numpy as np
import shapely
from calibration import FILL, IMAGE_SIZE
from model_report import log

# Ultralytics merges the windows of an image with Fast-NMS on probabilistic IoU at 0.3, one class at a time.
MERGE_IOU = 0.3
# Fast-NMS compares at most this many boxes at a time against every higher-scoring box, to bound memory.
MERGE_BLOCK = 256


class Window(NamedTuple):
    """One queued DOTA window: image name, top-left origin (x, y), tile (width, height), and last-window flag."""

    image: str
    origin: tuple[int, int]
    size: tuple[int, int]
    last: bool


def window_image(image_rgb: np.ndarray, window: tuple[int, int, int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """Cut one window into an owned <=1024x1024 RGB tile and its top-left (x, y) image origin."""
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
    """Merge an image's window detections class by class with Fast-NMS at MERGE_IOU."""
    return detections[class_nms(detections[:, :5], detections[:, 5], detections[:, 6], MERGE_IOU)]


def class_nms(boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
    """Return kept indices after per-class Fast-NMS, in ascending class order, best score first."""
    # Ultralytics offsets each class by 7680 px so Fast-NMS never suppresses across classes. Running per class matches.
    kept = [np.zeros(0, dtype=np.int64)]
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        kept.append(members[_fast_nms(boxes[members], scores[members], threshold)])

    return np.concatenate(kept)


def _fast_nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    # A box is dropped when any higher-scoring box overlaps it by threshold or more, even one dropped itself.
    order = np.argsort(-scores, kind="stable")
    boxes = boxes[order]
    keep = np.ones(len(boxes), dtype=bool)
    for start in range(0, len(boxes), MERGE_BLOCK):
        stop = min(start + MERGE_BLOCK, len(boxes))
        higher = np.arange(stop)[:, None] < np.arange(start, stop)
        keep[start:stop] = ~((_probiou(boxes[:stop], boxes[start:stop]) >= threshold) & higher).any(axis=0)

    return order[keep]


def _covariance(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def ground_truth(content: bytes, classes: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (N, 4, 2) polygons, class indices, and difficult flags from a DOTA label file."""
    # Lines with fewer than nine fields, such as imagesource and gsd headers, are skipped as the DOTA devkit does.
    rows = [line.split() for line in content.decode().splitlines()]
    rows = [row for row in rows if len(row) >= 9]

    polygons = np.asarray([row[:8] for row in rows], dtype=np.float64).reshape(-1, 4, 2)
    labels = np.asarray([classes.index(row[8]) for row in rows], dtype=np.int64)
    difficult = np.asarray([len(row) > 9 and int(row[9]) != 0 for row in rows], dtype=bool)

    return polygons, labels, difficult


def best_overlaps(detections: np.ndarray, truths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each detection's best polygon IoU and truth index (-1 if none), breaking ties to the lowest index."""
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
