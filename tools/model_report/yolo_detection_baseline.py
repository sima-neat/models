"""Decode raw YOLO detector heads on the host and score them as the model's accuracy.py does.

NumPy stands in for Neat's BoxDecode with the public algorithms: YOLOv8 distribution focal loss (DFL) boxes for
YOLOv8, YOLO11 and YOLO-World, and YOLOX grid boxes. Both keep the best class of each cell, then run greedy
class-aware NMS. The native decoder can round boxes, order equal scores and cap candidates differently.
"""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import onnxruntime as ort

from . import log, onnx_baseline

# Boxes of different classes sit this many pixels apart, so one NMS pass never compares two classes.
CLASS_OFFSET = 7680


@dataclass(frozen=True)
class Selection:
    """The detection settings that the model's inference.py gives Neat's BoxDecode."""

    top_k: int
    score_threshold: float
    iou_threshold: float

    def __str__(self) -> str:
        return f"score at least {self.score_threshold}, class-wise NMS IoU {self.iou_threshold}, top {self.top_k}"


def decode_dfl(
    box_heads: list[np.ndarray],
    class_heads: list[np.ndarray],
    strides: tuple[int, ...],
    selection: Selection,
    *,
    logits: bool,
) -> np.ndarray:
    """Return letterbox [x1, y1, x2, y2, score, class] rows from NCHW DFL and class heads, one level per stride.

    Each box edge is a distribution over bins, and its expected bin is the edge's distance from the cell center in
    cells. Class heads hold logits when logits is true, else sigmoid probabilities.
    """
    distributions = _cells(box_heads, strides)
    scores = _cells(class_heads, strides)
    bins = distributions.shape[1] // 4
    if distributions.shape[1] != 4 * bins:
        raise ValueError(f"DFL heads need four equal edge distributions, got {distributions.shape[1]} channels")

    # The sigmoid keeps the order of logits, so the best logit names the best class.
    classes = scores.argmax(axis=1)
    best = scores.max(axis=1)
    best = _sigmoid(best) if logits else best.astype(np.float64)
    (cells,) = np.nonzero(best >= selection.score_threshold)

    edges = distributions[cells].reshape(-1, 4, bins).astype(np.float64)
    weights = np.exp(edges - edges.max(axis=2, keepdims=True))
    distances = (weights / weights.sum(axis=2, keepdims=True)) @ np.arange(bins)

    centers, cell_strides = _grid(box_heads, strides, offset=0.5)
    centers, cell_strides = centers[cells], cell_strides[cells]
    corners = np.hstack([centers - distances[:, :2], centers + distances[:, 2:]]) * cell_strides

    return _class_nms(corners, best[cells], classes[cells], selection)


def decode_yolox(heads: list[np.ndarray], strides: tuple[int, ...], selection: Selection) -> np.ndarray:
    """Return letterbox [x1, y1, x2, y2, score, class] rows from YOLOX's NCHW (box, objectness, class) heads.

    Heads interleave per level, as surgery.py orders them. A cell's score is sigmoid(objectness) times its best
    sigmoid class probability. Its box center is (offset + cell index) * stride and its size exp(size) * stride.
    """
    boxes = _cells(heads[0::3], strides).astype(np.float64)
    objectness = _sigmoid(_cells(heads[1::3], strides)[:, 0])
    probabilities = _sigmoid(_cells(heads[2::3], strides))

    classes = probabilities.argmax(axis=1)
    scores = objectness * probabilities.max(axis=1)
    (cells,) = np.nonzero(scores >= selection.score_threshold)

    cell_index, cell_strides = _grid(heads[0::3], strides, offset=0.0)
    centers = (boxes[cells, :2] + cell_index[cells]) * cell_strides[cells]
    sizes = np.exp(boxes[cells, 2:].clip(-80, 80)) * cell_strides[cells]
    corners = np.hstack([centers - sizes / 2, centers + sizes / 2])

    return _class_nms(corners, scores[cells], classes[cells], selection)


def restore(boxes: np.ndarray, geometry: tuple, width: int, height: int) -> np.ndarray:
    """Map letterbox rows to the original image with calibration.letterbox_geometry(width, height), clipped to it."""
    gain, _, (left, top, _, _) = geometry
    restored = boxes.copy()
    restored[:, :4] = (boxes[:, :4] - [left, top, left, top]) / gain
    restored[:, 0:4:2] = restored[:, 0:4:2].clip(0, width)
    restored[:, 1:4:2] = restored[:, 1:4:2].clip(0, height)

    return restored


def encode_prompts(
    session: ort.InferenceSession, lookup: np.ndarray, selectors: np.ndarray, slots: int
) -> dict[str, np.ndarray]:
    """Encode YOLO-World prompts one per slot, from calibration.tokenize's token vectors and end-of-text selectors.

    Returns the detector's text_embeddings [1, slots, 512] of unit CLIP vectors and prompt_mask [1, slots].
    """
    vectors = np.zeros((1, slots, 512), np.float32)
    mask = np.zeros((1, slots), np.float32)
    for slot, (tokens, selector) in enumerate(zip(lookup, selectors, strict=True)):
        # The graph takes NCHW: [1, 512, 1, 77] token vectors and a [1, 1, 1, 96] end-of-text selector.
        inputs = {
            "token_embeddings": np.ascontiguousarray(tokens.transpose(2, 0, 1)[None]),
            "eos_selector": np.ascontiguousarray(selector.transpose(0, 2, 1)[None]),
        }
        (vector,) = session.run(None, inputs)
        vector = vector.reshape(512)

        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or abs(norm - 1) > 0.02:
            raise RuntimeError(f"invalid CLIP result for prompt slot {slot}")

        vectors[0, slot] = vector / norm
        mask[0, slot] = 1

    return {"text_embeddings": vectors, "prompt_mask": mask}


def score(
    args: argparse.Namespace,
    accuracy: ModuleType,
    dataset: tuple,
    graphs: dict[Path, ort.InferenceSession],
    preprocess: Callable[[bytes], np.ndarray],
    detect: Callable[[np.ndarray, int, int], np.ndarray],
    conditions: str,
) -> int:
    """Run detect on each selected image and save accuracy.py's COCO scores with onnx_baseline.save.

    preprocess is calibration.preprocess_image, which returns one HWC float32 letterbox. detect takes it as an NCHW
    batch with the image's width and height and returns original-image [x1, y1, x2, y2, score, class] rows.
    """
    ground_truth, image_ids, available, categories = dataset
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)
    image_dir = args.dataset_dir / accuracy.IMAGES

    def load_image(record: dict) -> np.ndarray:
        image = preprocess((image_dir / record["file_name"]).read_bytes())
        return np.ascontiguousarray(image.transpose(2, 0, 1)[None])

    rows = []
    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            boxes = detect(image, record["width"], record["height"])
            rows.append(accuracy.coco_rows(boxes, record["id"], categories))

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")

    if args.validate_only:
        return 0

    detections = np.concatenate(rows)
    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(args, graphs, image_ids, available, metrics, conditions)

    return 0


def _cells(heads: list[np.ndarray], strides: tuple[int, ...]) -> np.ndarray:
    """Concatenate NCHW heads into [cells, channels], row-major from the first stride to the last."""
    if len(heads) != len(strides) or any(head.ndim != 4 or head.shape[0] != 1 for head in heads):
        raise ValueError(f"expected {len(strides)} single-image NCHW heads, got {[head.shape for head in heads]}")

    channels = {head.shape[1] for head in heads}
    if len(channels) != 1:
        raise ValueError(f"heads disagree on channels: {[head.shape for head in heads]}")

    cells = np.concatenate([head[0].reshape(head.shape[1], -1).T for head in heads])
    if not np.isfinite(cells).all():
        raise ValueError("detector output contains non-finite values")

    return cells


def _grid(heads: list[np.ndarray], strides: tuple[int, ...], *, offset: float) -> tuple[np.ndarray, np.ndarray]:
    """Return each cell's (x, y) index plus offset, in cells, and its stride, in _cells order."""
    positions, cell_strides = [], []
    for head, stride in zip(heads, strides, strict=True):
        rows, columns = head.shape[2:]
        if (rows * stride, columns * stride) != (heads[0].shape[2] * strides[0], heads[0].shape[3] * strides[0]):
            raise ValueError(f"head {head.shape} does not match stride {stride}")
        x, y = np.meshgrid(np.arange(columns) + offset, np.arange(rows) + offset)
        positions.append(np.stack([x, y], axis=-1).reshape(-1, 2))
        cell_strides.append(np.full((rows * columns, 1), stride))

    return np.concatenate(positions), np.concatenate(cell_strides)


def _class_nms(corners: np.ndarray, scores: np.ndarray, classes: np.ndarray, selection: Selection) -> np.ndarray:
    """Keep the best top_k boxes, best first, after dropping each box that overlaps a better one of its class.

    Greedy NMS over all classes at once, with boxes offset by class, keeps the same boxes as NMS per class.
    """
    shifted = corners + (classes * CLASS_OFFSET)[:, None]
    order = np.argsort(-scores, kind="stable")
    kept = []
    while len(order) and len(kept) < selection.top_k:
        best, order = order[0], order[1:]
        kept.append(best)
        order = order[_iou(shifted[best], shifted[order]) <= selection.iou_threshold]

    kept = np.array(kept, dtype=np.int64)

    return np.column_stack([corners[kept], scores[kept], classes[kept]])


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one x1, y1, x2, y2 box with each of boxes."""
    width = (np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0])).clip(0)
    height = (np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1])).clip(0)
    overlap = width * height

    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    return overlap / (area + areas - overlap + 1e-9)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values.astype(np.float64).clip(-80, 80)))
