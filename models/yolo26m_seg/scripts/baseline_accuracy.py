r"""Score YOLO26m-seg's ten converted FP32 heads and mask prototypes on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo26m_seg/scripts/requirements-accuracy.txt

    python models/yolo26m_seg/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, COCO results and scorer, and inference.py's mask restoration. ONNX
Runtime runs the graph instead of the MPK. OpenCV and NumPy stand in for Neat's letterbox and YoloV26Seg BoxDecode,
with the same geometry, selection, 160x160 masks and rounding. Resampling and float rounding can differ from the
DevKit. Masks are restored in this process rather than in accuracy.py's worker processes.
"""

from __future__ import annotations

import accuracy
import calibration
import surgery
from inference import Yolo26mSeg
from model_report import yolo_instance_baseline

CONDITIONS = (
    f"{surgery.IMAGE_SIZE}x{surgery.IMAGE_SIZE} letterbox, one class per cell, "
    f"top {Yolo26mSeg.TOP_K}, threshold {Yolo26mSeg.SCORE_THRESHOLD}, no NMS, masks decoded at 160x160"
)


def main(argv: list[str] | None = None) -> int:
    return yolo_instance_baseline.segmentation(
        __file__,
        __doc__,
        argv,
        accuracy=accuracy,
        calibration=calibration,
        surgery=surgery,
        model=Yolo26mSeg,
        conditions=CONDITIONS,
        decode=yolo_instance_baseline.decode_yolo26_segmentation,
    )


if __name__ == "__main__":
    raise SystemExit(main())
