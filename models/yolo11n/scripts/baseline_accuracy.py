r"""Score YOLO11n's converted FP32 heads on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo11n/scripts/requirements-accuracy.txt

    python models/yolo11n/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, category order and COCO scorer, and calibration.py's RGB reader and centered
letterbox. NumPy stands in for Neat's YoloV8 BoxDecode with inference.py's defaults: the sigmoid of each cell's best
class logit when it scores at least 0.001, class-wise NMS at IoU 0.7 and the best 300, in letterbox pixels mapped
back to the image. BoxDecode returns whole-pixel corners, and can order equal scores and cap candidates differently.
Neat's letterbox can resize with different rounding than calibration.py's OpenCV letterbox.
"""

from __future__ import annotations

import accuracy
from calibration import IMAGE_SIZE, letterbox_geometry, preprocess_image
from model_report import onnx_baseline
from model_report import yolo_detection_baseline as baseline
from surgery import INPUT, OUTPUTS, STRIDES

# Yolo11n's default detection settings, which accuracy.py measures with.
SELECTION = baseline.Selection(top_k=300, score_threshold=0.001, iou_threshold=0.7)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)
    dataset = accuracy.load_dataset(args.dataset_dir, args.limit)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    def detect(image, width, height):
        # bbox_0..2 then class_logit_0..2, from stride 8 to 32.
        heads = session.run(OUTPUTS, {INPUT: image})
        boxes = baseline.decode_dfl(heads[:3], heads[3:], STRIDES, SELECTION, logits=True)
        return baseline.restore(boxes, letterbox_geometry(width, height), width, height)

    conditions = f"{IMAGE_SIZE}x{IMAGE_SIZE} letterbox, best class per cell, {SELECTION}"
    return baseline.score(args, accuracy, dataset, {graph: session}, preprocess_image, detect, conditions)


if __name__ == "__main__":
    raise SystemExit(main())
