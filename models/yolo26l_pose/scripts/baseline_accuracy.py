r"""Score YOLO26l-pose's nine converted FP32 heads on the keypoint-labelled COCO val2017 images.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo26l_pose/scripts/requirements-accuracy.txt

    python models/yolo26l_pose/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, COCO results and scorer. ONNX Runtime runs the graph instead of the MPK.
OpenCV and NumPy stand in for Neat's letterbox and YoloV26Pose decoder with inference.py's settings, no NMS and
whole-pixel boxes and keypoints. Resampling and float rounding can differ from the DevKit.
"""

from __future__ import annotations

import accuracy
import calibration
import surgery
from inference import Yolo26lPose
from model_report import yolo_instance_baseline

CONDITIONS = (
    f"{surgery.IMAGE_SIZE}x{surgery.IMAGE_SIZE} letterbox, top {Yolo26lPose.TOP_K}, "
    f"threshold {Yolo26lPose.SCORE_THRESHOLD}, no NMS, whole-pixel boxes and keypoints"
)


def main(argv: list[str] | None = None) -> int:
    return yolo_instance_baseline.pose(
        __file__,
        __doc__,
        argv,
        accuracy=accuracy,
        calibration=calibration,
        surgery=surgery,
        model=Yolo26lPose,
        conditions=CONDITIONS,
    )


if __name__ == "__main__":
    raise SystemExit(main())
