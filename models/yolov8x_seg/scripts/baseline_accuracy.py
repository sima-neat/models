r"""Score YOLOv8x-seg's ten converted FP32 heads and mask prototypes on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolov8x_seg/scripts/requirements-accuracy.txt

    python models/yolov8x_seg/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, COCO results with RLE masks and scorer, and inference.py's letterbox
and decoder with its NMS. ONNX Runtime runs the graph instead of the MPK and returns float32 heads, so nothing is
dequantized, and its NCHW outputs are transposed to the MPK's NHWC layout. Masks decode in this process rather than
in accuracy.py's decoder pool.
"""

from __future__ import annotations

import accuracy
import calibration
import surgery
from inference import IMAGE_SIZE, Yolov8xSeg
from model_report import yolo_instance_baseline

CONDITIONS = (
    f"{IMAGE_SIZE}x{IMAGE_SIZE} letterbox, threshold {Yolov8xSeg.SCORE_THRESHOLD}, "
    f"best {Yolov8xSeg.MAX_CANDIDATES} anchor/class pairs, class-aware NMS at IoU {Yolov8xSeg.NMS_IOU_THRESHOLD}, "
    f"top {Yolov8xSeg.TOP_K}"
)


def main(argv: list[str] | None = None) -> int:
    return yolo_instance_baseline.segmentation(
        __file__,
        __doc__,
        argv,
        accuracy=accuracy,
        calibration=calibration,
        surgery=surgery,
        model=Yolov8xSeg,
        conditions=CONDITIONS,
    )


if __name__ == "__main__":
    raise SystemExit(main())
