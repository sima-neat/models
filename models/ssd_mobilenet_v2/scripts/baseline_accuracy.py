"""Score SSD-MobileNet V2's converted FP32 heads on COCO val2017. See docs/local-accuracy-development.md.

Shares accuracy.py's image selection, RGB reader and COCO scorer. ONNX Runtime runs the heads in FP32, and
detr_baseline.stretch and boxdecode.py replace Neat's stretch and Ssd BoxDecode with inference.py's defaults (best class
per anchor, class-wise NMS, whole-pixel boxes). OpenCV resize and FP64 decoding can round differently.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import accuracy
import numpy as np
import onnxruntime as ort
import surgery
from calibration import IMAGE_SIZE, MEAN, STD
from inference import SsdMobilenetV2
from model_report import boxdecode, detr_baseline, onnx_baseline

SELECTION = boxdecode.Selection(
    top_k=SsdMobilenetV2.TOP_K,
    score_threshold=SsdMobilenetV2.SCORE_THRESHOLD,
    iou_threshold=SsdMobilenetV2.NMS_IOU_THRESHOLD,
)
# TensorFlow lists its held-out images in research/object_detection/data/mscoco_minival_ids.txt.
CONDITIONS = (
    f"{IMAGE_SIZE}x{IMAGE_SIZE} stretch, best class per anchor, {SELECTION}; "
    "the checkpoint may have been trained on all but 996 of the val2017 images"
)

# TensorFlow's anchors. Each level has a square of its scale, two shapes per aspect ratio, and a square between its
# scale and the next, as fractions of the input. The first level has three smaller anchors instead.
SCALES = (0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.0)
SHAPES = np.sqrt([[2, 1 / 2], [1 / 2, 2], [3, 1 / 3], [1 / 3, 3]])
PRIOR_SIZES = [
    np.vstack([[[scale] * 2], scale * SHAPES, [[np.sqrt(scale * following)] * 2]])
    for scale, following in pairwise(SCALES)
]
PRIOR_SIZES[0] = np.vstack([[[0.1] * 2], SCALES[0] * SHAPES[:2]])
# Each anchor's channels hold y, x, height and width, and its scores are one sigmoid per class.
DECODING = {"box_order": (1, 0, 3, 2), "softmax": False}


def predict(session: ort.InferenceSession, dataset_dir: Path, records: list[dict]) -> np.ndarray:
    """Run the graph on each image and return COCO rows decoded as Neat's Ssd box decoder does."""
    rows = []

    def prepare(image: np.ndarray) -> np.ndarray:
        return detr_baseline.stretch(image, IMAGE_SIZE, IMAGE_SIZE, MEAN, STD)

    def detect(record: dict, image: np.ndarray) -> None:
        boxes = decode(onnx_baseline.run_heads(session, surgery, image), record["width"], record["height"])
        rows.append(accuracy.coco_rows(boxes, record["id"]))

    detr_baseline.predict(accuracy, dataset_dir, records, prepare, detect)

    return np.concatenate(rows)


def decode(heads: list[np.ndarray], width: int, height: int) -> np.ndarray:
    """Return [x1, y1, x2, y2, score, class] rows in the pixels of the original width x height image."""
    levels = len(PRIOR_SIZES)
    boxes = boxdecode.decode_ssd(heads[:levels], heads[levels:], PRIOR_SIZES, IMAGE_SIZE, SELECTION, **DECODING)

    return boxdecode.restore_stretched(boxes, IMAGE_SIZE, width, height)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    detections = predict(session, args.dataset_dir, records)
    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(args, {graph: session}, image_ids, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
