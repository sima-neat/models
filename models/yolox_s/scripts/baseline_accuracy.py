r"""Score YOLOX-s's converted FP32 heads on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolox_s/scripts/requirements-accuracy.txt

    python models/yolox_s/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, category order and COCO scorer, and calibration.py's BGR reader. preproc.py and
boxdecode.py stand in for Neat's letterbox and YoloX BoxDecode with inference.py's settings: BGR pixels from 0 to
255, objectness times the best class probability of each cell, class-wise NMS and whole-pixel boxes. OpenCV's resize
and FP64 decoding can round differently than the DevKit.
"""

from __future__ import annotations

import accuracy
import numpy as np
import surgery
from calibration import IMAGE_SIZE, decode_image
from model_report import boxdecode, onnx_baseline, preproc
from model_report import yolo_detection_baseline as baseline

# YoloxS's detection settings, which accuracy.py measures with.
SELECTION = boxdecode.Selection(top_k=1000, score_threshold=0.001, iou_threshold=0.65)


def preprocess(content: bytes) -> np.ndarray:
    """Return the BGR letterbox with pixels from 0 to 255, as HWC float32."""
    return preproc.letterbox(decode_image(content), IMAGE_SIZE).astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)
    dataset = accuracy.load_dataset(args.dataset_dir, args.limit)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    def detect(image, width, height):
        # bbox, objectness_logit and class_logit for each stride from 8 to 32.
        heads = onnx_baseline.run_heads(session, surgery, image)
        boxes = boxdecode.decode_yolox(heads, surgery.STRIDES, SELECTION)
        return boxdecode.restore(boxes, IMAGE_SIZE, width, height)

    conditions = f"{IMAGE_SIZE}x{IMAGE_SIZE} centered BGR letterbox, objectness times best class, {SELECTION}"
    return baseline.score(args, accuracy, dataset, {graph: session}, preprocess, detect, conditions)


if __name__ == "__main__":
    raise SystemExit(main())
