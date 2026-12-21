r"""Score YOLOv8s's converted FP32 heads on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolov8s/scripts/requirements-accuracy.txt

    python models/yolov8s/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, category order and COCO scorer. preproc.py and boxdecode.py stand in
for Neat's letterbox and YoloV8 BoxDecode with inference.py's defaults: the best class of each cell, class-wise NMS
and whole-pixel boxes. OpenCV's resize and FP64 decoding can round differently than the DevKit.
"""

from __future__ import annotations

import accuracy
import numpy as np
import surgery
from calibration import IMAGE_SIZE, decode_image
from model_report import boxdecode, onnx_baseline, preproc
from model_report import yolo_detection_baseline as baseline

# Yolov8s's default detection settings, which accuracy.py measures with.
SELECTION = boxdecode.Selection(top_k=300, score_threshold=0.001, iou_threshold=0.7)


def preprocess(content: bytes) -> np.ndarray:
    """Return the RGB letterbox scaled to [0, 1], as HWC float32."""
    image = preproc.letterbox(decode_image(content), IMAGE_SIZE)
    return image.astype(np.float32) / np.float32(255)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)
    dataset = accuracy.load_dataset(args.dataset_dir, args.limit)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    def detect(image, width, height):
        # bbox_0..2 then class_logit_0..2, from stride 8 to 32.
        heads = onnx_baseline.run_heads(session, surgery, image)
        boxes = boxdecode.decode_dfl(heads[:3], heads[3:], surgery.STRIDES, SELECTION, logits=True)
        return boxdecode.restore(boxes, IMAGE_SIZE, width, height)

    conditions = f"{IMAGE_SIZE}x{IMAGE_SIZE} letterbox, best class per cell, {SELECTION}"
    return baseline.score(args, accuracy, dataset, {graph: session}, preprocess, detect, conditions)


if __name__ == "__main__":
    raise SystemExit(main())
