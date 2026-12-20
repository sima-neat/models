r"""Score YOLOX-x's converted FP32 heads on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolox_x/scripts/requirements-accuracy.txt

    python models/yolox_x/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, category order and COCO scorer, and calibration.py's BGR reader and centered
letterbox with pixels from 0 to 255, which Neat's preprocessing repeats. NumPy stands in for Neat's YoloX BoxDecode
with inference.py's settings: each cell's objectness times its best class probability when it scores at least
0.001, class-wise NMS at IoU 0.65 and the best 1000, in letterbox pixels mapped back to the image. BoxDecode can
round boxes, order equal scores and cap candidates differently, and Neat's resize can round differently.
"""

from __future__ import annotations

import accuracy
from calibration import IMAGE_SIZE, letterbox_geometry, preprocess_image
from model_report import onnx_baseline
from model_report import yolo_detection_baseline as baseline
from surgery import INPUT, OUTPUTS, STRIDES

# YoloxX's detection settings, which accuracy.py measures with.
SELECTION = baseline.Selection(top_k=1000, score_threshold=0.001, iou_threshold=0.65)


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)
    dataset = accuracy.load_dataset(args.dataset_dir, args.limit)

    graph = args.model_dir / "model.onnx"
    session = onnx_baseline.open_session(graph)

    def detect(image, width, height):
        # bbox, objectness_logit and class_logit for each stride from 8 to 32.
        heads = session.run(OUTPUTS, {INPUT: image})
        boxes = baseline.decode_yolox(heads, STRIDES, SELECTION)
        return baseline.restore(boxes, letterbox_geometry(width, height), width, height)

    conditions = f"{IMAGE_SIZE}x{IMAGE_SIZE} centered BGR letterbox, objectness times best class, {SELECTION}"
    return baseline.score(args, accuracy, dataset, {graph: session}, preprocess_image, detect, conditions)


if __name__ == "__main__":
    raise SystemExit(main())
