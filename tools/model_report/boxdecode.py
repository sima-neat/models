"""Decode detector heads on the host as Neat's BoxDecode does by default, for baseline_accuracy.py only.

Each decode function takes single-image NCHW heads, one per stride, and returns [x1, y1, x2, y2, score, class] rows
in model-input pixels, best first. restore() then maps the rows to the original image. The selection rules, NMS
arithmetic and coordinate rounding are Neat 0.6.2's. Scores and boxes use FP64 here and FP32 there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DFL_BINS = 16


@dataclass(frozen=True)
class Selection:
    """The detection settings that the model's inference.py gives BoxDecode. No iou_threshold means no NMS."""

    top_k: int
    score_threshold: float
    iou_threshold: float | None = None

    def __str__(self) -> str:
        nms = "no NMS" if self.iou_threshold is None else f"class-wise NMS IoU {self.iou_threshold}"
        return f"score at least {self.score_threshold}, {nms}, top {self.top_k}"


def decode_ltrb(
    box_heads: list[np.ndarray], class_heads: list[np.ndarray], strides: tuple[int, ...], selection: Selection
) -> np.ndarray:
    """Decode YOLO26 heads: four distances in cells from the cell center to the box edges, and class logits."""
    distances = _cells(box_heads, strides).astype(np.float64)
    logits = _cells(class_heads, strides)
    centers, cell_strides = _grid(box_heads, class_heads, strides, offset=0.5)

    corners = np.hstack([centers - distances[:, :2], centers + distances[:, 2:]]) * cell_strides

    return _select(corners, _sigmoid(logits.max(axis=1)), logits.argmax(axis=1), selection)


def decode_pose(
    box_heads: list[np.ndarray],
    person_heads: list[np.ndarray],
    keypoint_heads: list[np.ndarray],
    strides: tuple[int, ...],
    selection: Selection,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode YOLO26 pose heads: decode_ltrb's distances, one person logit, and an x, y, visibility per keypoint.

    Returns the rows, all of class 0, and their [N, keypoints, 3] keypoints in model-input pixels. The raw x and y are
    offsets in cells from the cell center, and visibility is a logit. selection must not ask for NMS.
    """
    distances = _cells(box_heads, strides).astype(np.float64)
    scores = _sigmoid(_cells(person_heads, strides)[:, 0])
    centers, cell_strides = _grid(box_heads, person_heads, strides, offset=0.5)
    corners = np.hstack([centers - distances[:, :2], centers + distances[:, 2:]]) * cell_strides

    # Without NMS the class column only passes through, so it can carry the cell that owns the keypoints.
    rows = _select(corners, scores, np.arange(len(corners)), selection)
    cells = rows[:, 5].astype(int)
    rows[:, 5] = 0

    raw = _cells(keypoint_heads, strides)
    raw = raw.reshape(len(raw), -1, 3)[cells].astype(np.float64)
    points = (centers[cells, None] + raw[..., :2]) * cell_strides[cells, None]

    return rows, np.concatenate([points, _sigmoid(raw[..., 2:])], axis=2)


def decode_dfl(
    box_heads: list[np.ndarray],
    class_heads: list[np.ndarray],
    strides: tuple[int, ...],
    selection: Selection,
    *,
    logits: bool,
) -> np.ndarray:
    """Decode YOLOv8 heads, which YOLO11 and YOLO-World share, with distribution focal loss (DFL) boxes.

    Each box edge is a distribution over bins, and its expected bin is the edge's distance from the cell center in
    cells. Class heads hold logits when logits is true, else sigmoid probabilities.
    """
    distributions = _cells(box_heads, strides)
    if distributions.shape[1] != 4 * DFL_BINS:
        raise ValueError(f"expected {4 * DFL_BINS} DFL channels, got {distributions.shape[1]}")

    edges = distributions.reshape(-1, 4, DFL_BINS).astype(np.float64)
    weights = np.exp(edges - edges.max(axis=2, keepdims=True))
    distances = (weights / weights.sum(axis=2, keepdims=True)) @ np.arange(DFL_BINS)

    centers, cell_strides = _grid(box_heads, class_heads, strides, offset=0.5)
    corners = np.hstack([centers - distances[:, :2], centers + distances[:, 2:]]) * cell_strides

    # The sigmoid keeps the order of logits, so the best logit names the best class.
    class_scores = _cells(class_heads, strides)
    best = class_scores.max(axis=1)
    scores = _sigmoid(best) if logits else best.astype(np.float64)

    return _select(corners, scores, class_scores.argmax(axis=1), selection)


def decode_yolox(heads: list[np.ndarray], strides: tuple[int, ...], selection: Selection) -> np.ndarray:
    """Decode YOLOX heads, interleaved per stride as box, objectness logit and class logits.

    A cell's score is sigmoid(objectness) times its best sigmoid class probability. Its box center is
    (offset + cell index) * stride and its size exp(size) * stride.
    """
    box_heads, objectness_heads, class_heads = heads[0::3], heads[1::3], heads[2::3]
    boxes = _cells(box_heads, strides).astype(np.float64)
    objectness = _cells(objectness_heads, strides)[:, 0]
    logits = _cells(class_heads, strides)
    cell_index, cell_strides = _grid(box_heads, class_heads, strides, offset=0.0)

    centers = (boxes[:, :2] + cell_index) * cell_strides
    # The clip only prevents overflow: _select drops a box this small or this large.
    sizes = np.exp(boxes[:, 2:].clip(-80, 80)) * cell_strides
    corners = np.hstack([centers - sizes / 2, centers + sizes / 2])
    scores = _sigmoid(objectness) * _sigmoid(logits.max(axis=1))

    return _select(corners, scores, logits.argmax(axis=1), selection)


def decode_ssd(
    box_heads: list[np.ndarray],
    class_heads: list[np.ndarray],
    prior_sizes: list[np.ndarray],
    size: int,
    selection: Selection,
    *,
    box_order: tuple[int, int, int, int],
    softmax: bool,
) -> np.ndarray:
    """Decode SSD heads: per anchor, four encoded box values and one logit per class, where class 0 is background.

    prior_sizes holds each level's [anchors, 2] widths and heights as fractions of the size x size input. box_order
    names the channels that hold x, y, width and height. Scores are a softmax over every class, background included, or
    a sigmoid per class. Each anchor keeps only its best foreground class.
    """
    corners, scores, classes = [], [], []
    for box_head, class_head, priors in zip(box_heads, class_heads, prior_sizes, strict=True):
        anchors = len(priors)
        rows, columns = box_head.shape[2:]
        if box_head.shape[:2] != (1, 4 * anchors) or class_head.shape[2:] != (rows, columns):
            raise ValueError(f"heads {box_head.shape} and {class_head.shape} do not match {anchors} anchors per cell")

        if not (np.isfinite(box_head).all() and np.isfinite(class_head).all()):
            raise ValueError("detector output contains non-finite values")

        # Equal scores then keep cell order, and anchor order within a cell.
        boxes = box_head[0].transpose(1, 2, 0).reshape(rows, columns, anchors, 4)[..., box_order].astype(np.float64)
        logits = class_head[0].transpose(1, 2, 0).reshape(rows * columns * anchors, -1).astype(np.float64)

        x, y = np.meshgrid((np.arange(columns) + 0.5) / columns, (np.arange(rows) + 0.5) / rows)
        centers = np.stack([x, y], axis=-1)[:, :, None] + boxes[..., :2] * 0.1 * priors
        # The clip only prevents overflow: _select drops a box this small or this large.
        extents = np.exp((boxes[..., 2:] * 0.2).clip(-80, 80)) * priors
        corners.append(np.concatenate([centers - extents / 2, centers + extents / 2], axis=-1).reshape(-1, 4) * size)

        if softmax:
            probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
        else:
            probabilities = _sigmoid(logits)

        scores.append(probabilities[:, 1:].max(axis=1))
        classes.append(logits[:, 1:].argmax(axis=1) + 1)

    return _select(np.concatenate(corners), np.concatenate(scores), np.concatenate(classes), selection)


def restore(rows: np.ndarray, size: int, width: int, height: int) -> np.ndarray:
    """Map rows from a centered size x size letterbox to whole pixels of the width x height image, clipped to it."""
    image_size = np.array([width, height])
    scale = max(width, height) / size
    # BoxDecode centers the image exactly, although preprocessing resizes and pads it by whole pixels.
    margin = (size * scale - image_size) / 2

    start = (rows[:, :2] * scale - margin).clip(0, image_size)
    end = (rows[:, 2:4] * scale - margin).clip(0, image_size)

    return _whole_pixels(start, end, rows)


def restore_stretched(rows: np.ndarray, size: int, width: int, height: int) -> np.ndarray:
    """Map rows from an image stretched to size x size to whole pixels of the width x height image, clipped to it."""
    image_size = np.array([width, height])
    scale = image_size / size
    start = (rows[:, :2] * scale).clip(0, image_size)
    end = (rows[:, 2:4] * scale).clip(0, image_size)

    return _whole_pixels(start, end, rows)


def restore_keypoints(keypoints: np.ndarray, size: int, width: int, height: int) -> np.ndarray:
    """Map x, y, visibility keypoints to whole pixels of the width x height image, as restore() maps box origins."""
    image_size = np.array([width, height])
    scale = max(width, height) / size
    margin = (size * scale - image_size) / 2
    points = _round((keypoints[..., :2] * scale - margin).clip(0, image_size))

    return np.concatenate([points, keypoints[..., 2:]], axis=2)


def _whole_pixels(start: np.ndarray, end: np.ndarray, rows: np.ndarray) -> np.ndarray:
    # BoxDecode rounds the origin and extent separately. Rounding the far corner can shift it by one pixel.
    origin = _round(start)
    extent = _round(end - start)

    return np.hstack([origin, origin + extent, rows[:, 4:]])


def _cells(heads: list[np.ndarray], strides: tuple[int, ...]) -> np.ndarray:
    """Concatenate NCHW heads into [cells, channels], row-major from the first stride to the last."""
    if len(heads) != len(strides) or any(head.ndim != 4 or head.shape[0] != 1 for head in heads):
        raise ValueError(f"expected {len(strides)} single-image NCHW heads, got {[head.shape for head in heads]}")

    if len({head.shape[1] for head in heads}) != 1:
        raise ValueError(f"heads disagree on channels: {[head.shape for head in heads]}")

    cells = np.concatenate([head[0].reshape(head.shape[1], -1).T for head in heads])
    if not np.isfinite(cells).all():
        raise ValueError("detector output contains non-finite values")

    return cells


def _grid(
    box_heads: list[np.ndarray], class_heads: list[np.ndarray], strides: tuple[int, ...], *, offset: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return each cell's (x, y) index plus offset, in cells, and its stride, in _cells order."""
    model_height, model_width = (side * strides[0] for side in box_heads[0].shape[2:])
    positions, cell_strides = [], []
    for box_head, class_head, stride in zip(box_heads, class_heads, strides, strict=True):
        rows, columns = box_head.shape[2:]
        if (rows * stride, columns * stride) != (model_height, model_width) or class_head.shape[2:] != (rows, columns):
            raise ValueError(f"heads {box_head.shape} and {class_head.shape} do not match stride {stride}")

        x, y = np.meshgrid(np.arange(columns) + offset, np.arange(rows) + offset)
        positions.append(np.stack([x, y], axis=-1).reshape(-1, 2))
        cell_strides.append(np.full((rows * columns, 1), stride))

    return np.concatenate(positions), np.concatenate(cell_strides)


def _select(corners: np.ndarray, scores: np.ndarray, classes: np.ndarray, selection: Selection) -> np.ndarray:
    """Return the best top_k rows, best first, after the score threshold, geometry check and class-wise NMS.

    Equal scores keep cell order. A box BoxDecode rejects takes no slot and suppresses nothing.
    """
    areas = np.prod(corners[:, 2:] - corners[:, :2], axis=1)
    ordered = (corners[:, 2:] > corners[:, :2]).all(axis=1)
    bounded = (np.abs(corners) <= 10_000_000).all(axis=1) & (areas < np.iinfo(np.int32).max)
    (candidates,) = np.nonzero((scores >= selection.score_threshold) & ordered & bounded & (areas >= 0.5))
    candidates = candidates[np.argsort(-scores[candidates], kind="stable")]

    if selection.iou_threshold is None:
        kept = candidates[: selection.top_k]
    else:
        kept = _class_nms(candidates, corners, areas, classes, selection)

    return np.column_stack([corners[kept], scores[kept], classes[kept]])


def _class_nms(
    candidates: np.ndarray, corners: np.ndarray, areas: np.ndarray, classes: np.ndarray, selection: Selection
) -> np.ndarray:
    """Return up to top_k candidates, best first, without those that overlap a better one of the same class.

    BoxDecode compares whole-pixel corners, rounded areas and IoU in steps of 1/256.
    """
    corners = _round(corners[candidates]).astype(np.int64)
    areas = _round(areas[candidates]).astype(np.int64)
    classes = classes[candidates]
    suppressing_iou = int(_round(np.float64(selection.iou_threshold * 256))) + 1

    kept = []
    remaining = np.arange(len(candidates))
    while len(remaining) and len(kept) < selection.top_k:
        best, remaining = remaining[0], remaining[1:]
        kept.append(best)

        start = np.maximum(corners[best, :2], corners[remaining, :2])
        end = np.minimum(corners[best, 2:], corners[remaining, 2:])
        overlap = (end - start).clip(0).prod(axis=1)
        union = areas[best] + areas[remaining] - overlap

        same_class = classes[remaining] == classes[best]
        overlaps = (overlap > 0) & (union > 0) & (256 * overlap >= suppressing_iou * union)
        remaining = remaining[~(same_class & overlaps)]

    return candidates[kept]


def _round(values: np.ndarray) -> np.ndarray:
    """Round to the nearest whole number, halves away from zero, as C's lround does."""
    return np.copysign(np.floor(np.abs(values) + 0.5), values)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values.astype(np.float64).clip(-80, 80)))
