"""Score RF-DETR Medium's converted FP32 backbone and decoder on COCO val2017.

See docs/local-accuracy-development.md for host baseline setup and commands.

Shared with accuracy.py: image selection, RGB reader, COCO scorer, and RfDetrMedium's proposal selection and default
limits. Host replacements: OpenCV bilinear stretch and NumPy ImageNet normalization stand in for Neat preprocessing,
ONNX Runtime exchanges NumPy arrays between sessions, and host box decoding stands in for Neat's DetrFocal BoxDecode.
"""

from __future__ import annotations

from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
import surgery
from calibration import MEAN, STD
from inference import RfDetrMedium
from model_report import detr_baseline, onnx_baseline

CONDITIONS = "576x576 stretch, ImageNet normalization, 300 proposals, top 300 box-class pairs, threshold 0.001"


def decode_boxes(
    dets: np.ndarray,
    labels: np.ndarray,
    width: int,
    height: int,
    *,
    top_k: int = RfDetrMedium.RANKED_PAIRS,
    score_threshold: float = RfDetrMedium.SCORE_THRESHOLD,
) -> np.ndarray:
    """Decode FP32 decoder [cx, cy, w, h] boxes and class logits into float32 [N, 6] image-pixel detections."""
    if not 1 <= top_k <= RfDetrMedium.RANKED_PAIRS:
        raise ValueError(f"top_k must be from 1 to {RfDetrMedium.RANKED_PAIRS}, got {top_k!r}")

    if not 0 <= score_threshold <= 1:
        raise ValueError(f"score_threshold must be between 0 and 1, got {score_threshold!r}")

    if dets.dtype != np.float32 or labels.dtype != np.float32:
        raise ValueError(f"expected float32 decoder outputs, got {dets.dtype} and {labels.dtype}")

    if dets.shape != (1, RfDetrMedium.QUERY_COUNT, 4) or labels.shape != (
        1,
        RfDetrMedium.QUERY_COUNT,
        RfDetrMedium.CLASSES,
    ):
        raise ValueError(f"unexpected decoder outputs: dets={dets.shape}, labels={labels.shape}")

    if not (np.isfinite(dets).all() and np.isfinite(labels).all()):
        raise ValueError("decoder output contains non-finite values")

    logits = np.clip(labels[0], -80, 80)
    scores = (1.0 / (1.0 + np.exp(-logits))).ravel()

    # RF-DETR ranks all pairs before dropping unused categories. Only valid detections count toward top_k.
    order = np.argsort(-scores, kind="stable")[: RfDetrMedium.RANKED_PAIRS]

    valid_categories = ~np.isin(order % RfDetrMedium.CLASSES, RfDetrMedium.UNUSED_CATEGORIES)
    above_threshold = scores[order] >= score_threshold
    order = order[valid_categories & above_threshold]

    cx, cy, w, h = dets[0, order // RfDetrMedium.CLASSES].T
    x1 = np.clip((cx - w / 2) * width, 0, width)
    y1 = np.clip((cy - h / 2) * height, 0, height)
    x2 = np.clip((cx + w / 2) * width, 0, width)
    y2 = np.clip((cy + h / 2) * height, 0, height)

    non_empty = (x2 > x1) & (y2 > y1)
    categories = (order % RfDetrMedium.CLASSES).astype(np.float32)
    boxes = np.stack([x1, y1, x2, y2, scores[order], categories], axis=1)

    return boxes[non_empty][:top_k]


def predict(
    backbone: ort.InferenceSession, decoder: ort.InferenceSession, dataset_dir: Path, records: list[dict]
) -> np.ndarray | list:
    limits = detr_baseline.model_settings(RfDetrMedium)
    rows = []

    def prepare(image: np.ndarray) -> np.ndarray:
        return detr_baseline.stretch(image, surgery.IMAGE_SIZE, surgery.IMAGE_SIZE, MEAN, STD)

    def detect(record: dict, image: np.ndarray) -> None:
        features, scores, boxes = backbone.run(
            [surgery.FEATURES, surgery.SCORES, surgery.BOXES], {surgery.INPUT: image}
        )
        proposals = RfDetrMedium.select_top_proposals(scores, boxes)
        dets, labels = decoder.run(surgery.OUTPUTS, {surgery.FEATURES: features, surgery.PROPOSALS: proposals})

        detections = decode_boxes(dets, labels, record["width"], record["height"], **limits)
        rows.append(accuracy.coco_rows(detections, record["id"]))

    detr_baseline.predict(accuracy, dataset_dir, records, prepare, detect)

    return np.concatenate(rows) if rows else []


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    backbone_graph = args.model_dir / "backbone.onnx"
    decoder_graph = args.model_dir / "decoder.onnx"
    backbone = onnx_baseline.open_session(backbone_graph)
    decoder = onnx_baseline.open_session(decoder_graph)

    detections = predict(backbone, decoder, args.dataset_dir, records)
    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(
        args, {backbone_graph: backbone, decoder_graph: decoder}, image_ids, available, metrics, CONDITIONS
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
