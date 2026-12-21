r"""Score YOLOv8s-seg's ten converted FP32 heads and mask prototypes on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolov8s_seg/scripts/requirements-accuracy.txt

    python models/yolov8s_seg/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, COCO results and scorer, and inference.py's mask restoration. ONNX
Runtime runs the graph instead of the MPK. OpenCV and NumPy stand in for Neat's letterbox and YoloV8Seg BoxDecode,
with the same geometry, selection, class-wise NMS, 160x160 masks and rounding. Resampling and float rounding can
differ from the DevKit. Masks are restored in this process rather than in accuracy.py's worker processes.
"""

from __future__ import annotations

import accuracy
import calibration
import surgery
from inference import Yolov8sSeg
from model_report import yolo_instance_baseline

CONDITIONS = (
    f"{surgery.IMAGE_SIZE}x{surgery.IMAGE_SIZE} letterbox, one class per cell, "
    f"threshold {Yolov8sSeg.SCORE_THRESHOLD}, class-wise NMS at IoU {Yolov8sSeg.NMS_IOU_THRESHOLD}, "
    f"top {Yolov8sSeg.TOP_K}, masks decoded at 160x160"
)


def main(argv: list[str] | None = None) -> int:
    return yolo_instance_baseline.segmentation(
        __file__,
        __doc__,
        argv,
        accuracy=accuracy,
        calibration=calibration,
        surgery=surgery,
        model=Yolov8sSeg,
        conditions=CONDITIONS,
        decode=yolo_instance_baseline.decode_dfl_segmentation,
    )


if __name__ == "__main__":
    raise SystemExit(main())
