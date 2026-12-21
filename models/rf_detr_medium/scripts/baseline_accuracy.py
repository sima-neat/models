r"""Score RF-DETR Medium's converted FP32 backbone and decoder on COCO val2017.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up, with this model's requirements-accuracy.txt. --model-dir is the directory that step 4 of
docs/getting-started.md writes. $dataset is a directory with val2017/ and annotations/instances_val2017.json.

    python models/rf_detr_medium/scripts/baseline_accuracy.py \
        --model-dir build/rf_detr_medium/onnx \
        --dataset "coco-2017-val=$dataset" \
        --output build/rf_detr_medium/baseline

It writes reference.json and reference-metrics.yaml to build/rf_detr_medium/baseline.

Use accuracy.py's image selection, RGB reader and COCO scorer, and RfDetrMedium's proposal selection
and box decoding with its default limits. OpenCV's bilinear stretch and NumPy's ImageNet normalization stand in
for Neat's preprocessing, so resize rounding can differ from the DevKit. The two sessions exchange NumPy arrays
where infer() copies the backbone outputs to the decoder.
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


def predict(
    backbone: ort.InferenceSession, decoder: ort.InferenceSession, dataset_dir: Path, records: list[dict]
) -> np.ndarray | list:
    """Run the two ONNX components with the same proposal selection and box decoding as the DevKit."""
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

        detections = RfDetrMedium.decode_boxes(dets, labels, record["width"], record["height"], **limits)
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
