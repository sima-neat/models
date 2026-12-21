"""Score a YOLO segmentation or pose model's converted FP32 heads on COCO val2017 with ONNX Runtime.

A model's baseline_accuracy.py passes its own accuracy, calibration and surgery modules and its inference.py class,
so the image selection, RGB reader, COCO results and scorer are the ones its MPK is measured with. ONNX Runtime runs
the graph instead of the MPK. A segmentation model passes decode_yolo26_segmentation or decode_dfl_segmentation, which
stands in for Neat 0.6.2's BoxDecode. pose() uses boxdecode.py.
"""

from __future__ import annotations

import contextlib
import io
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import onnxruntime as ort
from faster_coco_eval import COCO
from model_inputs import subset

from . import boxdecode, log, onnx_baseline, preproc

# Neat's segmentation decoder takes 160x160 prototypes and returns masks of that size.
MASK_SIZE = 160


def segmentation(
    script: str,
    description: str,
    argv: list[str] | None,
    *,
    accuracy: ModuleType,
    calibration: ModuleType,
    surgery: ModuleType,
    model: type,
    conditions: str,
    decode: Callable[..., tuple[np.ndarray, np.ndarray]],
) -> int:
    """Score masks and boxes from one result set with accuracy.py's dataset loader, COCO results and evaluate().

    decode stands in for the BoxDecode of the model's heads: decode_yolo26_segmentation or decode_dfl_segmentation.
    """
    args = onnx_baseline.parse_args(script, description, argv)

    ground_truth, image_ids, available, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    # A class without an NMS threshold, such as YOLO26's, runs no NMS.
    selection = boxdecode.Selection(model.TOP_K, model.SCORE_THRESHOLD, getattr(model, "NMS_IOU_THRESHOLD", None))

    def prepare(image: np.ndarray) -> np.ndarray:
        return preproc.letterbox(image, surgery.IMAGE_SIZE).astype(np.float32) / np.float32(255)

    def results(heads: list[np.ndarray], record: dict) -> list[dict]:
        boxes, masks = decode(heads, surgery.STRIDES, selection, record["width"], record["height"])
        return accuracy.coco_results(boxes, masks, record, categories)

    detections = predict(session, args.dataset_dir, records, accuracy, calibration, surgery, prepare, results)

    if args.validate_only:
        return 0

    if not detections:
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(args, {graph: session}, image_ids, available, metrics, conditions)

    return 0


def pose(
    script: str,
    description: str,
    argv: list[str] | None,
    *,
    accuracy: ModuleType,
    calibration: ModuleType,
    surgery: ModuleType,
    model: type,
    conditions: str,
) -> int:
    """Score keypoints and person boxes on the images with labelled keypoints, as accuracy.py does.

    preproc.letterbox and boxdecode.decode_pose stand in for Neat's preprocessing and YoloV26Pose decoder.
    """
    args = onnx_baseline.parse_args(script, description, argv)

    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(args.dataset_dir / accuracy.ANNOTATIONS))
    available = accuracy.scored_image_ids(ground_truth)
    image_ids = subset.sample(available, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)
    categories = ground_truth.getCatIds()
    if len(categories) != 1:
        raise SystemExit(f"expected the single COCO person category, found {categories}")

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    size, strides = surgery.IMAGE_SIZE, surgery.STRIDES
    selection = boxdecode.Selection(model.TOP_K, model.SCORE_THRESHOLD)

    def prepare(image: np.ndarray) -> np.ndarray:
        return preproc.letterbox(image, size).astype(np.float32) / np.float32(255)

    def results(heads: list[np.ndarray], record: dict) -> list[dict]:
        # bbox_0..2, class_logit_0..2, then keypoint_0..2, from stride 8 to 32.
        rows, keypoints = boxdecode.decode_pose(heads[:3], heads[3:6], heads[6:], strides, selection)

        width, height = record["width"], record["height"]
        rows = boxdecode.restore(rows, size, width, height)
        # inference.py passes clamp_to, because rounding can move a far corner one pixel past the image.
        boxes = rows[:, :4].clip(0, [width, height, width, height])
        keypoints = boxdecode.restore_keypoints(keypoints, size, width, height)
        people = accuracy.PosePredictions(boxes=boxes, scores=rows[:, 4], keypoints=keypoints)

        return accuracy.coco_results(people, record["id"], categories[0])

    detections = predict(session, args.dataset_dir, records, accuracy, calibration, surgery, prepare, results)

    if args.validate_only:
        return 0

    if not detections:
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    with contextlib.redirect_stdout(io.StringIO()):
        scored = ground_truth.loadRes(detections)
    stats = accuracy.score(ground_truth, scored, "keypoints", image_ids)
    stats |= accuracy.score(ground_truth, scored, "bbox", image_ids)
    metrics = {name: stats[name] for name in accuracy.METRICS}
    onnx_baseline.save(args, {graph: session}, image_ids, len(available), metrics, conditions)

    return 0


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
