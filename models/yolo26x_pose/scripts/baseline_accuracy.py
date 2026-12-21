r"""Score YOLO26x-pose's nine converted FP32 heads on the keypoint-labelled COCO val2017 images.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo26x_pose/scripts/requirements-accuracy.txt

    python models/yolo26x_pose/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, COCO results and scorer, calibration.py's letterbox, which
inference.py repeats, and inference.py's decoder.
ONNX Runtime runs the graph instead of the MPK, and its NCHW heads are transposed to the MPK's NHWC layout.
"""

from __future__ import annotations

import accuracy
import calibration
import surgery
from inference import IMAGE_SIZE, Yolo26xPose
from model_report import yolo_instance_baseline

CONDITIONS = (
    f"{IMAGE_SIZE}x{IMAGE_SIZE} letterbox, top {Yolo26xPose.TOP_K}, threshold {Yolo26xPose.SCORE_THRESHOLD}, no NMS"
)


def main(argv: list[str] | None = None) -> int:
    return yolo_instance_baseline.pose(
        __file__,
        __doc__,
        argv,
        accuracy=accuracy,
        calibration=calibration,
        surgery=surgery,
        model=Yolo26xPose,
        conditions=CONDITIONS,
    )


if __name__ == "__main__":
    raise SystemExit(main())
