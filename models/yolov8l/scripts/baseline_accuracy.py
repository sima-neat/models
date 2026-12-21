r"""Score YOLOv8l's six converted FP32 heads on COCO val2017.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up. --model-dir is the directory that step 4 of docs/getting-started.md writes. $dataset is a directory with
val2017/ and annotations/instances_val2017.json.

    python models/yolov8l/scripts/baseline_accuracy.py \
        --model-dir build/yolov8l/onnx \
        --dataset "coco-2017-val=$dataset" \
        --output build/yolov8l/baseline

It writes reference.json and reference-metrics.yaml to build/yolov8l/baseline.

The image selection, RGB reader, category order and COCO scorer are accuracy.py's. preproc.py and boxdecode.py stand in
for Neat's letterbox and YoloV8 BoxDecode with inference.py's defaults: the best class of each cell, class-wise NMS
and whole-pixel boxes. OpenCV's resize and FP64 decoding can round differently than the DevKit.
"""

from __future__ import annotations

from functools import partial

import accuracy
import numpy as np
import onnxruntime as ort
import surgery
from calibration import IMAGE_SIZE, decode_image
from inference import Yolov8l
from model_report import boxdecode, onnx_baseline, preproc
from model_report import yolo_detection_baseline as baseline

SELECTION = boxdecode.Selection(
    top_k=Yolov8l.TOP_K, score_threshold=Yolov8l.SCORE_THRESHOLD, iou_threshold=Yolov8l.NMS_IOU_THRESHOLD
)
CONDITIONS = f"{IMAGE_SIZE}x{IMAGE_SIZE} letterbox, best class per cell, {SELECTION}"


def preprocess(content: bytes) -> np.ndarray:
    """Return the RGB letterbox scaled to [0, 1], as HWC float32."""
    image = preproc.letterbox(decode_image(content), IMAGE_SIZE)
    return image.astype(np.float32) / np.float32(255)


def detect(session: ort.InferenceSession, image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Return [x1, y1, x2, y2, score, class] rows in the pixels of the original width x height image."""
    # bbox_0..2 then class_logit_0..2, from stride 8 to 32.
    heads = onnx_baseline.run_heads(session, surgery, image)
    boxes = boxdecode.decode_dfl(heads[:3], heads[3:], surgery.STRIDES, SELECTION, logits=True)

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
