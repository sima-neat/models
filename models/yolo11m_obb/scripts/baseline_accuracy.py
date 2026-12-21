r"""Score YOLO11m-obb's converted FP32 heads on DOTA-v1.0 val.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo11m_obb/scripts/requirements-accuracy.txt

    python models/yolo11m_obb/scripts/baseline_accuracy.py \
        --model-dir converted --dataset dota-v1-0-val=/path/to/dota --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
It shares accuracy.py's DOTA image draw and Task 1 scorer, and inference.py's windows and window merge. ONNX Runtime
runs each window in FP32. Generic host code stands in for Neat's letterbox and YoloV8Obb box decoder with the
settings of inference.py. OpenCV can round resized pixels differently from Neat, and the host decoder drops a box whose
overlap equals the NMS threshold, which Neat keeps.
"""

from __future__ import annotations

import accuracy
import calibration
import numpy as np
import surgery
from inference import OrientedDetections, Yolo11mObb
from model_report import obb_baseline

SELECTION = obb_baseline.Selection(Yolo11mObb.TOP_K, Yolo11mObb.SCORE_THRESHOLD, Yolo11mObb.NMS_IOU)


def decode(heads: list[np.ndarray]) -> np.ndarray:
    return obb_baseline.decode_dfl_obb(heads, surgery.STRIDES, SELECTION, Yolo11mObb.class_nms)


BASELINE = obb_baseline.ObbBaseline(Yolo11mObb, OrientedDetections, accuracy, calibration, surgery, decode)


def main(argv: list[str] | None = None) -> int:
    return BASELINE.main(__file__, __doc__, argv)


if __name__ == "__main__":
    raise SystemExit(main())
