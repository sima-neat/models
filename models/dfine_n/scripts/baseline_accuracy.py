r"""Score D-FINE Nano's converted FP32 backbone and decoder on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/dfine_n/scripts/requirements-accuracy.txt

    python models/dfine_n/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader and COCO scorer, and DfineN's query selection and box decoding.
OpenCV's bilinear stretch and the scale to [0, 1] stand in for Neat's preprocessing, so resize rounding can differ
from the DevKit. The two sessions exchange NumPy arrays where infer() passes the backbone's buffers to the decoder.
"""

from __future__ import annotations

from types import SimpleNamespace

import accuracy
import numpy as np
from calibration import IMAGE_SIZE, MEAN, STD
from inference import DfineN
from model_report import detr_baseline
from surgery import BACKBONE_OUTPUTS, DECODER_INPUTS, OUTPUTS

INPUT = "input"


def tensor(array: np.ndarray) -> SimpleNamespace:
    """Wrap a host array as the PyNeat output that DfineN.decode_boxes reads."""
    return SimpleNamespace(to_numpy=lambda copy: array)


def main(argv: list[str] | None = None) -> int:
    args, ground_truth, image_ids, available, records = detr_baseline.load(__file__, __doc__, argv, accuracy)
    graphs = detr_baseline.open_sessions(args.model_dir, "backbone.onnx", "decoder.onnx")
    backbone, decoder = graphs.values()
    rows = []

    def prepare(image: np.ndarray) -> np.ndarray:
        return detr_baseline.stretch(image, IMAGE_SIZE, IMAGE_SIZE, MEAN, STD)

    def detect(record: dict, image: np.ndarray) -> None:
        memory, content, scores, references = backbone.run(list(BACKBONE_OUTPUTS), {INPUT: image})
        queries = DfineN.select_top_queries(scores, content, references)

        outputs = decoder.run(list(OUTPUTS), dict(zip(DECODER_INPUTS, (memory, *queries), strict=True)))
        boxes = DfineN.decode_boxes([tensor(output) for output in outputs], record["width"], record["height"])
        rows.append(accuracy.coco_rows(boxes, record["id"]))

    detr_baseline.predict(accuracy, args.dataset_dir, records, prepare, detect)

    conditions = (
        f"{IMAGE_SIZE}x{IMAGE_SIZE} stretch, pixels scaled to [0, 1], top {DfineN.QUERY_COUNT} of "
        f"{DfineN.PROPOSALS} queries, top {DfineN.QUERY_COUNT} box-class pairs, no threshold"
    )
    detections = np.concatenate(rows) if rows else []
    detr_baseline.finish(args, accuracy, ground_truth, image_ids, available, detections, graphs, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
