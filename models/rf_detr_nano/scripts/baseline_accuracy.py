r"""Score RF-DETR Nano's converted FP32 backbone and decoder on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/rf_detr_nano/scripts/requirements-accuracy.txt

    python models/rf_detr_nano/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader and COCO scorer, and RfDetrNano's proposal selection
and box decoding. OpenCV's bilinear stretch and NumPy's ImageNet normalization stand in for Neat's
preprocessing, so resize rounding can differ from the DevKit. The two sessions exchange NumPy arrays
where infer() copies the backbone outputs to the decoder.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import accuracy
import cv2
import numpy as np
import onnxruntime as ort
from calibration import MEAN, STD
from inference import RfDetrNano
from model_report import log, onnx_baseline
from surgery import BOXES, FEATURES, IMAGE_SIZE, INPUT, OUTPUTS, PROPOSALS, SCORES


def preprocess(image: np.ndarray) -> np.ndarray:
    """Stretch RGB pixels to the backbone's ImageNet-normalized NCHW input."""
    resized = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    channels = resized.transpose(2, 0, 1)
    pixels = channels.astype(np.float32) / 255.0
    normalized = (pixels - MEAN) / STD

    return np.ascontiguousarray(normalized[None])


def predict(
    backbone: ort.InferenceSession,
    decoder: ort.InferenceSession,
    image_dir: Path,
    records: list[dict],
) -> np.ndarray:
    def load_image(record: dict) -> np.ndarray:
        image = accuracy.read_rgb(image_dir / record["file_name"], record)

        return preprocess(image)

    rows = []
    total = len(records)
    with contextlib.closing(accuracy.prefetched(load_image, records)) as images:
        for count, (record, image) in enumerate(zip(records, images, strict=True), start=1):
            features, proposal_scores, proposal_boxes = backbone.run([FEATURES, SCORES, BOXES], {INPUT: image})
            proposals = RfDetrNano.select_top_proposals(proposal_scores, proposal_boxes)

            dets, labels = decoder.run(OUTPUTS, {FEATURES: features, PROPOSALS: proposals})
            boxes = RfDetrNano.decode_boxes(dets, labels, record["width"], record["height"])
            rows.append(accuracy.coco_rows(boxes, record["id"]))

            if count == 1 or count % 250 == 0 or count == total:
                log(f"{count}/{total} images")

    return np.concatenate(rows)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    backbone_graph = args.model_dir / "backbone.onnx"
    decoder_graph = args.model_dir / "decoder.onnx"
    backbone = onnx_baseline.open_session(backbone_graph)
    decoder = onnx_baseline.open_session(decoder_graph)

    detections = predict(backbone, decoder, args.dataset_dir / accuracy.IMAGES, records)

    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit("RF-DETR Nano produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)

    conditions = (
        f"{IMAGE_SIZE}x{IMAGE_SIZE} stretch, ImageNet normalization, {RfDetrNano.QUERY_COUNT} proposals, "
        f"top {RfDetrNano.RANKED_PAIRS} box-class pairs, threshold {RfDetrNano.SCORE_THRESHOLD}"
    )
    graphs = {backbone_graph: backbone, decoder_graph: decoder}
    onnx_baseline.save(args, graphs, image_ids, available, metrics, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
