"""Decode an Ultralytics oriented-box model's FP32 heads on the host in place of Neat's decoders.

The baseline_accuracy.py of each YOLO11, YOLOv8 and YOLO26 OBB model runs its own windows and scoring around these.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .boxdecode import DFL_BINS, Selection, _cells, _grid, _sigmoid

# Keeps, per class, the boxes that rotated Fast-NMS keeps: (boxes, scores, classes, threshold) to their indices.
ClassNms = Callable[[np.ndarray, np.ndarray, np.ndarray, float], np.ndarray]


def decode_dfl_obb(
    heads: list[np.ndarray], strides: tuple[int, ...], selection: Selection, class_nms: ClassNms
) -> np.ndarray:
    """Return letterbox [x, y, w, h, angle, score, class] rows, best first, as Neat's YoloV8Obb decoder selects them.

    heads holds the NCHW DFL box logits, class logits, then angle logits, one level per stride in each group. Each
    cell keeps its best class. The angle is (sigmoid(logit) - 0.25) * pi. class_nms is the model's rotated Fast-NMS,
    which also merges the windows. It drops a box at the IoU threshold, where Neat keeps it.
    """
    levels = len(strides)
    box_heads, class_heads, angle_heads = heads[:levels], heads[levels : 2 * levels], heads[2 * levels :]
    distributions = _cells(box_heads, strides)
    logits = _cells(class_heads, strides)
    angle_logits = _cells(angle_heads, strides)[:, 0]
    centers, cell_strides = _grid(box_heads, class_heads, strides, offset=0.5)

    # The sigmoid keeps the order of logits, so the best logit names the best class.
    scores = _sigmoid(logits.max(axis=1))
    classes = logits.argmax(axis=1)
    (cells,) = np.nonzero(scores > selection.score_threshold)
    # Best first. Equal scores keep cell order.
    cells = cells[np.argsort(-scores[cells], kind="stable")]

    # Each side is a distribution over bins, and its expected bin is its distance from the cell center in cells.
    sides = distributions[cells].reshape(-1, 4, DFL_BINS).astype(np.float64)
    weights = np.exp(sides - sides.max(axis=2, keepdims=True))
    distances = (weights / weights.sum(axis=2, keepdims=True)) @ np.arange(DFL_BINS)

    angles = (_sigmoid(angle_logits[cells]) - 0.25) * np.pi
    boxes = _rotated_boxes(distances, angles, centers[cells], cell_strides[cells])
    rows = np.column_stack([boxes, scores[cells], classes[cells]])

    kept = np.sort(class_nms(boxes, scores[cells], classes[cells], selection.iou_threshold))

    return rows[kept[: selection.top_k]]


def decode_ltrb_obb(heads: list[np.ndarray], strides: tuple[int, ...], selection: Selection) -> np.ndarray:
    """Return letterbox [x, y, w, h, angle, score, class] rows, best first, as Neat's YoloV26Obb decoder selects them.

    heads holds the NCHW side distances in cells, class logits, then angles in radians, one level per stride in each
    group. The top_k cells with the best class scores are kept, then the top_k best cell-class pairs among them that
    score above the threshold. One cell can keep several classes, and there is no NMS.
    """
    levels = len(strides)
    box_heads, class_heads, angle_heads = heads[:levels], heads[levels : 2 * levels], heads[2 * levels :]
    distances = _cells(box_heads, strides).astype(np.float64)
    scores = _sigmoid(_cells(class_heads, strides))
    angles = _cells(angle_heads, strides)[:, 0].astype(np.float64)
    centers, cell_strides = _grid(box_heads, class_heads, strides, offset=0.5)

    # Best first. Equal scores keep cell order, then class order within a cell.
    best_cells = np.argsort(-scores.max(axis=1), kind="stable")[: selection.top_k]
    pair_scores = scores[best_cells].ravel()
    pairs = np.argsort(-pair_scores, kind="stable")[: selection.top_k]
    pairs = pairs[pair_scores[pairs] > selection.score_threshold]
    ranks, classes = np.divmod(pairs, scores.shape[1])
    cells = best_cells[ranks]

    boxes = _rotated_boxes(distances[cells], angles[cells], centers[cells], cell_strides[cells])

    return np.column_stack([boxes, pair_scores[pairs], classes])


def _rotated_boxes(distances: np.ndarray, angles: np.ndarray, centers: np.ndarray, strides: np.ndarray) -> np.ndarray:
    """Return [x, y, w, h, angle] rows in letterbox pixels from left, top, right and bottom distances in cells."""
    near, far = distances[:, :2], distances[:, 2:]

    # The box center is half the difference of opposite sides away from the cell center, in the box's rotated frame.
    cos, sin = np.cos(angles), np.sin(angles)
    along, across = ((far - near) / 2).T
    offsets = np.column_stack([along * cos - across * sin, along * sin + across * cos])

    return np.column_stack([(centers + offsets) * strides, (near + far) * strides, angles])
