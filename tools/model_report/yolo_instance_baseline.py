"""Run a YOLO segmentation or pose model's FP32 graph over COCO images, and decode segmentation heads on the host.

Each model's baseline_accuracy.py selects the images, sets the preprocessing and decoder settings, scores the results
and saves them. predict() runs the graph with the model's own preparation and decoding functions.
decode_yolo26_segmentation and decode_dfl_segmentation stand in for Neat 0.6.2's segmentation BoxDecode. boxdecode.py
decodes pose heads.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnxruntime as ort

from . import boxdecode, log, onnx_baseline

# Neat's segmentation decoder takes 160x160 prototypes and returns masks of that size.
MASK_SIZE = 160


def predict(
    session: ort.InferenceSession,
    dataset_dir: Path,
    records: list[dict],
    accuracy: ModuleType,
    calibration: ModuleType,
    surgery: ModuleType,
    prepare: Callable[[np.ndarray], np.ndarray],
    results: Callable[[list[np.ndarray], dict], list[dict]],
) -> list[dict]:
    """Run each selected image in selection order and return the COCO results of its NCHW heads."""
    image_dir = dataset_dir / accuracy.IMAGES

    def load_image(record: dict) -> np.ndarray:
        image = calibration.decode_image((image_dir / record["file_name"]).read_bytes())
        annotated = (record["height"], record["width"])
        if image.shape[:2] != annotated:
            raise ValueError(f"{record['file_name']} decodes to {image.shape[:2]}, annotated as {annotated}")

        return np.ascontiguousarray(prepare(image).transpose(2, 0, 1)[None])

    detections = []
    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            heads = onnx_baseline.run_heads(session, surgery, image)
            detections.extend(results(heads, record))

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")

    return detections


def decode_yolo26_segmentation(
    heads: list[np.ndarray], strides: tuple[int, ...], selection: boxdecode.Selection, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Decode YOLO26 heads, whose boxes are four edge distances in cells, as _decode_segmentation describes."""
    distances = boxdecode._cells(heads[: len(strides)], strides).astype(np.float64)

    return _decode_segmentation(distances, heads, strides, selection, width, height)


def decode_dfl_segmentation(
    heads: list[np.ndarray], strides: tuple[int, ...], selection: boxdecode.Selection, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Decode YOLOv8 heads, whose box edges are distributions over bins, as _decode_segmentation describes."""
    distributions = boxdecode._cells(heads[: len(strides)], strides)
    if distributions.shape[1] != 4 * boxdecode.DFL_BINS:
        raise ValueError(f"expected {4 * boxdecode.DFL_BINS} DFL channels, got {distributions.shape[1]}")

    # An edge's distance from the cell center, in cells, is its expected bin.
    edges = distributions.reshape(-1, 4, boxdecode.DFL_BINS).astype(np.float64)
    weights = np.exp(edges - edges.max(axis=2, keepdims=True))
    distances = (weights / weights.sum(axis=2, keepdims=True)) @ np.arange(boxdecode.DFL_BINS)

    return _decode_segmentation(distances, heads, strides, selection, width, height)


def _decode_segmentation(
    distances: np.ndarray,
    heads: list[np.ndarray],
    strides: tuple[int, ...],
    selection: boxdecode.Selection,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode box, class and mask coefficient heads and prototypes as pyneat.decode_segmentation returns them.

    distances holds each cell's left, top, right and bottom box edges, in cells from its center. Returns float32
    [x1, y1, x2, y2, score, class] rows in whole pixels of the width x height image, best first, and one uint8 mask
    per row on the letterboxed input.
    """
    levels = len(strides)
    box_heads, class_heads, coefficient_heads = (
        heads[start : start + levels] for start in range(0, 3 * levels, levels)
    )
    (prototypes,) = heads[3 * levels]

    centers, cell_strides = boxdecode._grid(box_heads, class_heads, strides, offset=0.5)
    corners = np.hstack([centers - distances[:, :2], centers + distances[:, 2:]]) * cell_strides
    logits = boxdecode._cells(class_heads, strides)
    scores = boxdecode._sigmoid(logits.max(axis=1))
    classes = logits.argmax(axis=1)

    # The class column only passes through without NMS, so here it carries the cell that owns the mask coefficients.
    every_cell = boxdecode.Selection(len(corners), selection.score_threshold)
    candidates = boxdecode._select(corners, scores, np.arange(len(corners)), every_cell)[:, 5].astype(int)
    if selection.iou_threshold is None:
        cells = candidates[: selection.top_k]
    else:
        areas = np.prod(corners[:, 2:] - corners[:, :2], axis=1)
        cells = boxdecode._class_nms(candidates, corners, areas, classes, selection)

    size = box_heads[0].shape[2] * strides[0]
    coefficients = boxdecode._cells(coefficient_heads, strides)[cells]
    masks = prototype_masks(prototypes, coefficients, corners[cells] / size)

    rows = np.column_stack([corners[cells], scores[cells], classes[cells]])
    boxes = boxdecode.restore(rows, size, width, height).astype(np.float32)
    # inference.py passes clamp_to, because rounding can move a far corner one pixel past the image.
    boxes[:, :4] = boxes[:, :4].clip(0, [width, height, width, height])

    return boxes, masks


def prototype_masks(prototypes: np.ndarray, coefficients: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Return 255 times each mask's probability, truncated to uint8 and zero outside its box, as BoxDecode does.

    prototypes is (channels, 160, 160), and corners holds each box as fractions of the model input.
    """
    if prototypes.shape[1:] != (MASK_SIZE, MASK_SIZE) or not np.isfinite(prototypes).all():
        raise ValueError(f"expected finite {MASK_SIZE}x{MASK_SIZE} prototypes, got {prototypes.shape}")

    logits = np.tensordot(coefficients, prototypes, axes=1)
    masks = (boxdecode._sigmoid(logits) * 255).astype(np.uint8)

    # BoxDecode crops at whole mask cells.
    x1, y1, x2, y2 = boxdecode._round(corners * MASK_SIZE).T[:, :, None]
    cells = np.arange(MASK_SIZE)
    columns = (cells >= x1) & (cells < x2)
    rows = (cells >= y1) & (cells < y2)

    return masks * (rows[:, :, None] & columns[:, None, :])
