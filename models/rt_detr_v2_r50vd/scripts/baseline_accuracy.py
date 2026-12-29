"""Score RT-DETRv2 R50vd's converted FP32 backbone and decoder on COCO val2017.

See docs/local-accuracy-development.md for host baseline setup and commands.

Shared with accuracy.py: image selection, RGB reader, COCO scorer, and RtDetrV2R50vd's query selection.
Host replacements: OpenCV bilinear stretch and [0, 1] scaling stand in for Neat preprocessing, ONNX Runtime
exchanges NumPy arrays between sessions, and host box decoding stands in for Neat's DetrFocal BoxDecode.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import IMAGE_SIZE, MEAN, STD
from inference import RtDetrV2R50vd
from model_report import detr_baseline, onnx_baseline
from surgery import BACKBONE_OUTPUTS, DECODER_INPUTS, OUTPUTS

INPUT = "input"
CONDITIONS = "640x640 stretch, pixels scaled to [0, 1], top 300 of 8400 queries, top 300 box-class pairs, no threshold"


def decode_boxes(outputs: Sequence[np.ndarray], width: int, height: int) -> np.ndarray:
    """Decode raw FP32 [pred_boxes, pred_logits] arrays into float32 [N, 6] boxes in image pixels."""
    if len(outputs) != 2:
        raise RuntimeError(f"expected the decoder's pred_boxes and pred_logits, got {len(outputs)} tensors")

    boxes, logits = outputs

    if boxes.dtype != np.float32 or logits.dtype != np.float32:
        raise ValueError(f"expected float32 decoder outputs, got {boxes.dtype} and {logits.dtype}")

    if boxes.shape != (1, RtDetrV2R50vd.QUERY_COUNT, 4) or logits.shape != (
        1,
        RtDetrV2R50vd.QUERY_COUNT,
        RtDetrV2R50vd.CLASSES,
    ):
        raise ValueError(f"unexpected decoder outputs: pred_boxes={boxes.shape}, pred_logits={logits.shape}")

    if not (np.isfinite(boxes).all() and np.isfinite(logits).all()):
        raise ValueError("decoder output contains non-finite values")

    clipped_logits = np.clip(logits[0], -80, 80)
    scores = (1.0 / (1.0 + np.exp(-clipped_logits))).ravel()
    order = np.argsort(-scores, kind="stable")[: RtDetrV2R50vd.QUERY_COUNT]

    cx, cy, w, h = boxes[0, order // RtDetrV2R50vd.CLASSES].T
    x1 = np.clip((cx - w / 2) * width, 0, width)
    y1 = np.clip((cy - h / 2) * height, 0, height)
    x2 = np.clip((cx + w / 2) * width, 0, width)
    y2 = np.clip((cy + h / 2) * height, 0, height)

    non_empty = (x2 > x1) & (y2 > y1)
    categories = np.asarray(RtDetrV2R50vd.CATEGORY_IDS, np.float32)[order % RtDetrV2R50vd.CLASSES]
    detections = np.stack([x1, y1, x2, y2, scores[order], categories], axis=1)

    return detections[non_empty]


def predict(
    backbone: ort.InferenceSession, decoder: ort.InferenceSession, dataset_dir: Path, records: list[dict]
) -> np.ndarray | list:
    rows = []

    def prepare(image: np.ndarray) -> np.ndarray:
        return detr_baseline.stretch(image, IMAGE_SIZE, IMAGE_SIZE, MEAN, STD)

    def detect(record: dict, image: np.ndarray) -> None:
        memory, content, scores, references = backbone.run(list(BACKBONE_OUTPUTS), {INPUT: image})
        queries = RtDetrV2R50vd.select_top_queries(scores, content, references)

        inputs = dict(zip(DECODER_INPUTS, (memory, *queries), strict=True))
        outputs = decoder.run(list(OUTPUTS), inputs)
        boxes = decode_boxes(outputs, record["width"], record["height"])
        rows.append(accuracy.coco_rows(boxes, record["id"]))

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
