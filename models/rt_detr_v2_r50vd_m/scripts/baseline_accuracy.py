"""Score RT-DETRv2 R50vd-m's converted FP32 backbone and decoder on COCO val2017.

See docs/local-accuracy-development.md for host baseline setup and commands.

Shared with accuracy.py: image selection, RGB reader, COCO scorer, and RtDetrV2R50vdM's query selection and box
decoding. Host replacements: OpenCV bilinear stretch and [0, 1] scaling stand in for Neat preprocessing, and ONNX
Runtime exchanges NumPy arrays between sessions.
"""

from __future__ import annotations

from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import MEAN, STD
from inference import RtDetrV2R50vdM
from model_report import detr_baseline, onnx_baseline
from surgery import BACKBONE_OUTPUTS, DECODER_INPUTS, DECODER_OUTPUTS, IMAGE_SIZE

INPUT = "input"
CONDITIONS = (
    "640x640 stretch, pixels scaled to [0, 1], top 300 of 8400 proposals, top 300 box-class pairs, no threshold"
)


def predict(
    backbone: ort.InferenceSession, decoder: ort.InferenceSession, dataset_dir: Path, records: list[dict]
) -> np.ndarray | list:
    rows = []

    def prepare(image: np.ndarray) -> np.ndarray:
        return detr_baseline.stretch(image, IMAGE_SIZE, IMAGE_SIZE, MEAN, STD)

    def detect(record: dict, image: np.ndarray) -> None:
        *maps, scores, offsets = backbone.run(list(BACKBONE_OUTPUTS), {INPUT: image})
        # The compiled backbone returns its maps channels last.
        queries = RtDetrV2R50vdM.select_queries(
            [feature_map.transpose(0, 2, 3, 1) for feature_map in maps], scores, offsets
        )

        outputs = decoder.run(list(DECODER_OUTPUTS), dict(zip(DECODER_INPUTS, (*maps, *queries), strict=True)))
        boxes = RtDetrV2R50vdM.decode_boxes(*outputs, record["width"], record["height"])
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
