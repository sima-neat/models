r"""Score D-FINE Nano's converted FP32 backbone and decoder on COCO val2017.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up, with this model's requirements-accuracy.txt. --model-dir is the directory that step 4 of
docs/getting-started.md writes. $dataset is a directory with val2017/ and annotations/instances_val2017.json.

    python models/dfine_n/scripts/baseline_accuracy.py \
        --model-dir build/dfine_n/onnx \
        --dataset "coco-2017-val=$dataset" \
        --output build/dfine_n/baseline

It writes reference.json and reference-metrics.yaml to build/dfine_n/baseline.

Use accuracy.py's image selection, RGB reader and COCO scorer, and DfineN's query selection and box decoding.
OpenCV's bilinear stretch and the scale to [0, 1] stand in for Neat's preprocessing, so resize rounding can differ
from the DevKit. The two sessions exchange NumPy arrays where infer() passes the backbone's buffers to the decoder.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import accuracy
import numpy as np
import onnxruntime as ort
from calibration import IMAGE_SIZE, MEAN, STD
from inference import DfineN
from model_report import detr_baseline, onnx_baseline
from surgery import BACKBONE_OUTPUTS, DECODER_INPUTS, OUTPUTS

INPUT = "input"
CONDITIONS = "640x640 stretch, pixels scaled to [0, 1], top 300 of 2000 queries, top 300 box-class pairs, no threshold"


def tensor(array: np.ndarray) -> SimpleNamespace:
    """Wrap a host array as the PyNeat output that DfineN.decode_boxes reads."""
    return SimpleNamespace(to_numpy=lambda copy: array)


def predict(
    backbone: ort.InferenceSession, decoder: ort.InferenceSession, dataset_dir: Path, records: list[dict]
) -> np.ndarray | list:
    """Run the two ONNX components with the same query selection and box decoding as the DevKit."""
    rows = []

    def prepare(image: np.ndarray) -> np.ndarray:
        return detr_baseline.stretch(image, IMAGE_SIZE, IMAGE_SIZE, MEAN, STD)

    def detect(record: dict, image: np.ndarray) -> None:
        memory, content, scores, references = backbone.run(list(BACKBONE_OUTPUTS), {INPUT: image})
        queries = DfineN.select_top_queries(scores, content, references)

        inputs = dict(zip(DECODER_INPUTS, (memory, *queries), strict=True))
        outputs = decoder.run(list(OUTPUTS), inputs)
        boxes = DfineN.decode_boxes([tensor(output) for output in outputs], record["width"], record["height"])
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
