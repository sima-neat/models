"""Provide accuracy.py with the WIDER FACE ground-truth reader and the benchmark's average precision.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DIFFICULTIES = ("easy", "medium", "hard")
# The benchmark's settings: a detection finds a face it overlaps by this IoU, and precision and recall are read at
# this many evenly spaced thresholds over the scores.
MATCH_IOU = 0.5
THRESHOLD_COUNT = 1000
# An image without a detection scores this [x1, y1, x2, y2, score] row, as OpenCV Zoo's port of the benchmark does, so
# every model scored on WIDER FACE here follows one convention.
PLACEHOLDER = np.array([[10.0, 10.0, 30.0, 30.0, 0.002]])


@dataclass(frozen=True, eq=False)
class GroundTruth:
    """WIDER FACE annotations by image name, an event folder and file such as 0--Parade/0_Parade_x.jpg."""

    # Every annotated face of an image as [x, y, width, height] rows in image pixels.
    boxes: dict[str, np.ndarray]
    # For each difficulty, the rows of an image's boxes that count. The other faces are ignored, not penalized.
    counted: dict[str, dict[str, np.ndarray]]


def read_ground_truth(directory: Path) -> GroundTruth:
    """Read the benchmark's three difficulty files, which each hold every box and the difficulty's own face list."""
    boxes: dict[str, np.ndarray] = {}
    counted: dict[str, dict[str, np.ndarray]] = {}

    for difficulty in DIFFICULTIES:
        tables = loadmat(directory / f"wider_{difficulty}_val.mat")
        counted[difficulty] = {}

        events = zip(tables["event_list"], tables["file_list"], tables["face_bbx_list"], tables["gt_list"], strict=True)
        for (event,), (files,), (faces,), (kept,) in events:
            for (file,), (image_boxes,), (image_kept,) in zip(files, faces, kept, strict=True):
                name = f"{event.item()}/{file.item()}.jpg"
                boxes[name] = image_boxes.astype(np.float64).reshape(-1, 4)
                # The files number an image's faces from one.
                counted[difficulty][name] = image_kept.astype(np.int64).reshape(-1) - 1

    return GroundTruth(boxes, counted)


def average_precision(
    predictions: dict[str, np.ndarray], boxes: dict[str, np.ndarray], counted: dict[str, np.ndarray], names: list[str]
) -> float:
    """Return one difficulty's average precision over the named images, as the WIDER FACE benchmark computes it.

    predictions holds [x1, y1, x2, y2, score, ...] rows per image, and an image without rows scores PLACEHOLDER. The
    benchmark stretches the scores of the whole run to [0, 1], sweeps a threshold over them, and takes the area under
    the precision-recall curve.
    """
    detections = {name: predictions[name] if len(predictions[name]) else PLACEHOLDER for name in names}
    scores = np.concatenate([rows[:, 4] for rows in detections.values()])
    lowest, span = scores.min(), np.ptp(scores)
    thresholds = 1 - np.arange(1, THRESHOLD_COUNT + 1) / THRESHOLD_COUNT

    found = np.zeros(THRESHOLD_COUNT)
    proposed = np.zeros(THRESHOLD_COUNT)
    faces = 0
    for name in names:
        faces += len(counted[name])
        rows, truth = detections[name], boxes[name]
        if not len(truth):
            continue

        rows = rows[np.argsort(-rows[:, 4], kind="stable")]
        # Equal scores, such as only placeholders, all rank at the top threshold.
        stretched = (rows[:, 4] - lowest) / span if span else np.ones(len(rows))
        counts = np.zeros(len(truth), dtype=bool)
        counts[counted[name]] = True
        found_so_far, proposed_so_far = match(rows[:, :4], truth, counts)

        # At each threshold, the detections at or above it are a prefix of the sorted rows.
        above = np.searchsorted(-stretched, -thresholds, side="right")
        some = above > 0
        found[some] += found_so_far[above[some] - 1]
        proposed[some] += proposed_so_far[above[some] - 1]

    if not faces:
        raise ValueError("no ground-truth faces to score")

    precision = np.divide(found, proposed, out=np.zeros(THRESHOLD_COUNT), where=proposed > 0)
    recall = found / faces

    # The area under the curve, with precision at each recall replaced by the best precision at any higher recall.
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.flatnonzero(recall[1:] != recall[:-1])

    return float(((recall[steps + 1] - recall[steps]) * precision[steps + 1]).sum())


def match(detections: np.ndarray, truth: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match [x1, y1, x2, y2] detections, best first, to an image's [x, y, width, height] faces.

    Returns, after each detection, how many counted faces are found so far and how many detections count so far. A
    detection takes the face it overlaps most. On an ignored face it does not count, and on a face already found
    or on no face it counts without finding one.
    """
    corners = np.column_stack((truth[:, :2], truth[:, :2] + truth[:, 2:]))
    overlaps = pixel_iou(detections, corners)

    is_found = np.zeros(len(truth), dtype=bool)
    is_proposal = np.ones(len(detections))
    found_so_far = np.zeros(len(detections))
    for index, row in enumerate(overlaps):
        best = row.argmax()
        if row[best] >= MATCH_IOU:
            if not counts[best]:
                is_proposal[index] = 0
            else:
                is_found[best] = True
        found_so_far[index] = is_found.sum()

    return found_so_far, np.cumsum(is_proposal)


def pixel_iou(boxes: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Return the IoU of each [x1, y1, x2, y2] box with each of others, counting both edge pixels like the benchmark."""
    areas = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    other_areas = (others[:, 2] - others[:, 0] + 1) * (others[:, 3] - others[:, 1] + 1)

    size = np.minimum(boxes[:, None, 2:], others[None, :, 2:]) - np.maximum(boxes[:, None, :2], others[None, :, :2]) + 1
    overlap = size.clip(min=0).prod(axis=2)

    return overlap / (areas[:, None] + other_areas[None, :] - overlap)
