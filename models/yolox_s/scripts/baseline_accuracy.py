r"""Score YOLOX-s's nine converted FP32 heads on COCO val2017.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up, with this model's requirements-accuracy.txt. --model-dir is the directory that step 4 of
docs/getting-started.md writes. $dataset is a directory with val2017/ and annotations/instances_val2017.json.

    python models/yolox_s/scripts/baseline_accuracy.py \
        --model-dir build/yolox_s/onnx \
        --dataset "coco-2017-val=$dataset" \
        --output build/yolox_s/baseline

It writes reference.json and reference-metrics.yaml to build/yolox_s/baseline.

The image selection, category order and COCO scorer are accuracy.py's, and the BGR reader is calibration.py's.
preproc.py and boxdecode.py stand in for Neat's letterbox and YoloX BoxDecode with inference.py's settings: BGR pixels
from 0 to 255, objectness times the best class probability of each cell, class-wise NMS and whole-pixel boxes. OpenCV's
resize and FP64 decoding can round differently than the DevKit.
"""

from __future__ import annotations

from functools import partial

import accuracy
import numpy as np
import onnxruntime as ort
import surgery
from calibration import IMAGE_SIZE, decode_image
from inference import YoloxS
from model_report import boxdecode, onnx_baseline, preproc
from model_report import yolo_detection_baseline as baseline

SELECTION = boxdecode.Selection(
    top_k=YoloxS.TOP_K, score_threshold=YoloxS.SCORE_THRESHOLD, iou_threshold=YoloxS.NMS_IOU_THRESHOLD
)
CONDITIONS = f"{IMAGE_SIZE}x{IMAGE_SIZE} centered BGR letterbox, objectness times best class, {SELECTION}"


def preprocess(content: bytes) -> np.ndarray:
    """Return the BGR letterbox with pixels from 0 to 255, as HWC float32."""
    return preproc.letterbox(decode_image(content), IMAGE_SIZE).astype(np.float32)


def detect(session: ort.InferenceSession, image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Return [x1, y1, x2, y2, score, class] rows in the pixels of the original width x height image."""
    # bbox, objectness_logit and class_logit for each stride from 8 to 32.
    heads = onnx_baseline.run_heads(session, surgery, image)
    boxes = boxdecode.decode_yolox(heads, surgery.STRIDES, SELECTION)

    return boxdecode.restore(boxes, IMAGE_SIZE, width, height)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    detections = baseline.predict(args.dataset_dir, records, categories, accuracy, preprocess, partial(detect, session))

    if args.validate_only:
        return 0

    if not len(detections):
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(args, {graph: session}, image_ids, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
