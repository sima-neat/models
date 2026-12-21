r"""Score YOLOv8n-seg's ten converted FP32 heads and mask prototypes on COCO val2017.

Run it on a host from the repository root, in the environment that "Baseline" in docs/local-accuracy-development.md
sets up. --model-dir is the directory that step 4 of docs/getting-started.md writes. $dataset is a directory with
val2017/ and annotations/instances_val2017.json.

    python models/yolov8n_seg/scripts/baseline_accuracy.py \
        --model-dir build/yolov8n_seg/onnx \
        --dataset "coco-2017-val=$dataset" \
        --output build/yolov8n_seg/baseline

It writes reference.json and reference-metrics.yaml to build/yolov8n_seg/baseline.

The image selection, RGB reader, COCO results and scorer are accuracy.py's, and the mask restoration is inference.py's.
ONNX Runtime runs the graph instead of the MPK. OpenCV and NumPy stand in for Neat's letterbox and YoloV8Seg BoxDecode
with inference.py's settings: one class per cell, class-wise NMS, 160x160 masks and whole-pixel boxes. Resampling and
float rounding can differ from the DevKit. Masks are restored in this process instead of accuracy.py's worker processes.
"""

from __future__ import annotations

import functools

import accuracy
import calibration
import numpy as np
import surgery
from inference import Yolov8nSeg
from model_report import boxdecode, onnx_baseline, preproc, yolo_instance_baseline

SELECTION = boxdecode.Selection(Yolov8nSeg.TOP_K, Yolov8nSeg.SCORE_THRESHOLD, Yolov8nSeg.NMS_IOU_THRESHOLD)
CONDITIONS = (
    f"{surgery.IMAGE_SIZE}x{surgery.IMAGE_SIZE} letterbox, one class per cell, "
    f"threshold {Yolov8nSeg.SCORE_THRESHOLD}, class-wise NMS at IoU {Yolov8nSeg.NMS_IOU_THRESHOLD}, "
    f"top {Yolov8nSeg.TOP_K}, masks decoded at 160x160"
)


def prepare_image(image: np.ndarray) -> np.ndarray:
    """Letterbox an RGB image and scale it to [0, 1], HWC float32, as Neat's preprocessing does."""
    return preproc.letterbox(image, surgery.IMAGE_SIZE).astype(np.float32) / np.float32(255)


def coco_detections(heads: list[np.ndarray], record: dict, categories: np.ndarray) -> list[dict]:
    """Decode one image's heads as Neat's YoloV8Seg BoxDecode does and return the COCO results accuracy.py scores."""
    boxes, input_masks = yolo_instance_baseline.decode_dfl_segmentation(
        heads, surgery.STRIDES, SELECTION, record["width"], record["height"]
    )

    return accuracy.coco_results(boxes, input_masks, record, categories)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    ground_truth, image_ids, available, categories = accuracy.load_dataset(args.dataset_dir, args.limit)
    records = onnx_baseline.coco_records(ground_truth, image_ids, validate_only=args.validate_only)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    image_results = functools.partial(coco_detections, categories=categories)
    detections = yolo_instance_baseline.predict(
        session, args.dataset_dir, records, accuracy, calibration, surgery, prepare_image, image_results
    )

    if args.validate_only:
        return 0

    if not detections:
        raise SystemExit(f"{args.model_id} produced no detections on the selected COCO images")

    metrics, _ = accuracy.evaluate(ground_truth, detections, image_ids)
    onnx_baseline.save(args, {graph: session}, image_ids, available, metrics, CONDITIONS)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
