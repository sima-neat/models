"""Score Faster R-CNN's converted FP32 backbone and box head on COCO val2017.

See docs/local-accuracy-development.md for host baseline setup and commands.

Shared with accuracy.py: image selection, RGB reader and COCO scorer. Host replacements: calibration.py's letterbox and
ImageNet normalization stand in for Neat preprocessing, ONNX Runtime runs both graphs, and calibration.py's NumPy
proposals and RoIAlign and the box decoding here stand in for inference.py's C kernel, which reads only the raw INT8
and BF16 values of an MPK.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import accuracy
import calibration
import numpy as np
import onnxruntime as ort
from inference import FasterRcnnResnet50FpnV2 as Detector
from model_report import detr_baseline, onnx_baseline
from surgery import BACKBONE_OUTPUT, BOX_HEAD_OUTPUTS, CLASSES, IMAGE, INPUT_HEIGHT, INPUT_WIDTH, REGION_GRID, REGIONS

# Torchvision's box head scales its deltas by these weights in training.
DELTA_WEIGHTS = np.array([10, 10, 5, 5], np.float32)
CONDITIONS = (
    f"{INPUT_WIDTH}x{INPUT_HEIGHT} top-left letterbox, ImageNet normalization, {REGIONS} proposals, "
    f"score threshold {Detector.SCORE_THRESHOLD}, class NMS at {Detector.NMS_THRESHOLD}, "
    f"top {Detector.MAX_DETECTIONS}"
)


def decode_detections(outputs: Sequence[np.ndarray], proposals: np.ndarray, picture: tuple[float, float]) -> np.ndarray:
    """Decode the box head's FP32 [class_logits, box_regression] into [N, 6] boxes in input pixels, best first."""
    for name, value in zip(BOX_HEAD_OUTPUTS, outputs, strict=True):
        if value.dtype != np.float32 or value.shape != BOX_HEAD_OUTPUTS[name] or not np.isfinite(value).all():
            raise ValueError(f"{name}: expected finite FP32 {BOX_HEAD_OUTPUTS[name]}, got {value.dtype} {value.shape}")

    logits, deltas = (calibration.region_rows(output)[: len(proposals)] for output in outputs)
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    scores /= scores.sum(axis=1, keepdims=True)

    # Class 0 is the background.
    regions, labels = np.nonzero(scores[:, 1:] > Detector.SCORE_THRESHOLD)
    labels += 1
    scores = scores[regions, labels]
    deltas = deltas.reshape(-1, CLASSES, 4)[regions, labels] / DELTA_WEIGHTS
    boxes = calibration.decode_boxes(deltas, proposals[regions], picture)

    order = np.argsort(-scores, kind="stable")
    order = order[(boxes[order, 2:] - boxes[order, :2] >= Detector.BOX_MIN_SIZE).all(axis=1)]
    boxes, scores, labels = boxes[order], scores[order], labels[order]

    kept = [np.zeros(0, int)]
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        kept.append(members[calibration.nms(boxes[members], Detector.NMS_THRESHOLD)])
    kept = np.sort(np.concatenate(kept))[: Detector.MAX_DETECTIONS]

    return np.column_stack([boxes[kept], scores[kept], labels[kept]]).astype(np.float32)


def predict(
    backbone: ort.InferenceSession, box_head: ort.InferenceSession, dataset_dir: Path, records: list[dict]
) -> np.ndarray | list:
    rows = []

    def detect(record: dict, prepared: tuple[np.ndarray, tuple[float, float]]) -> None:
        image, picture = prepared
        (cells,) = backbone.run([BACKBONE_OUTPUT], {IMAGE: np.ascontiguousarray(image.transpose(2, 0, 1)[None])})
        features, objectness, deltas = calibration.split_cells(cells)
        proposals = calibration.propose(objectness, deltas, picture)

        grid = calibration.tile_regions(calibration.roi_align(features, proposals))
        inputs = {REGION_GRID: np.ascontiguousarray(grid.transpose(2, 0, 1)[None])}
        boxes = decode_detections(box_head.run(list(BOX_HEAD_OUTPUTS), inputs), proposals, picture)

        boxes[:, :4] *= record["width"] / picture[0]
        rows.append(accuracy.coco_rows(boxes, record["id"]))

    detr_baseline.predict(accuracy, dataset_dir, records, calibration.preprocess_image, detect)

    return np.concatenate(rows) if rows else []


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    backbone_graph = args.model_dir / "backbone.onnx"
    box_head_graph = args.model_dir / "box_head.onnx"
    backbone = onnx_baseline.open_session(backbone_graph)
    box_head = onnx_baseline.open_session(box_head_graph)

    detections = predict(backbone, box_head, args.dataset_dir, records)
    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(
        args, {backbone_graph: backbone, box_head_graph: box_head}, image_ids, available, metrics, CONDITIONS
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
