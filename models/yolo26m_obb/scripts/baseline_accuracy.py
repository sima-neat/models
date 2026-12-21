r"""Score YOLO26m-obb's converted FP32 heads on DOTA-v1.0 val.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo26m_obb/scripts/requirements-accuracy.txt

    python models/yolo26m_obb/scripts/baseline_accuracy.py \
        --model-dir converted --dataset dota-v1-0-val=/path/to/dota --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
It shares accuracy.py's DOTA image draw and Task 1 scorer, and inference.py's windows and window merge. ONNX Runtime
runs each window in FP32. Generic host code stands in for Neat's letterbox and YoloV26Obb box decoder with the
settings of inference.py. OpenCV can round resized pixels differently from Neat, and the host decoder scores and places
boxes in FP64, where Neat uses mostly FP32.
"""

from __future__ import annotations

import accuracy
import calibration
import numpy as np
import surgery
from inference import OrientedDetections, Yolo26mObb
from model_report import obb_baseline

SELECTION = obb_baseline.Selection(Yolo26mObb.TOP_K, Yolo26mObb.SCORE_THRESHOLD)


def decode(heads: list[np.ndarray]) -> np.ndarray:
    return obb_baseline.decode_ltrb_obb(heads, surgery.STRIDES, SELECTION)


BASELINE = obb_baseline.ObbBaseline(Yolo26mObb, OrientedDetections, accuracy, calibration, surgery, decode)


def main(argv: list[str] | None = None) -> int:
    return BASELINE.main(__file__, __doc__, argv)


if __name__ == "__main__":
    raise SystemExit(main())
