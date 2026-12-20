r"""Score YOLO26l-obb's converted FP32 heads on DOTA-v1.0 val.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/yolo26l_obb/scripts/requirements-accuracy.txt

    python models/yolo26l_obb/scripts/baseline_accuracy.py \
        --model-dir converted --dataset dota-v1-0-val=/path/to/dota --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's DOTA image draw and Task 1 scorer, calibration.py's image reader and window
letterbox, and inference.py's window decoding, which keeps the best 300 box-class pairs above 0.01 without NMS,
and its window merge, as infer() runs them.
ONNX Runtime runs each window in FP32 before the same decoder merges the detections.
"""

from __future__ import annotations

import accuracy
import calibration
import surgery
from inference import OrientedDetections, Yolo26lObb
from model_report import obb_baseline

BASELINE = obb_baseline.ObbBaseline(Yolo26lObb, OrientedDetections, accuracy, calibration, surgery)


def main(argv: list[str] | None = None) -> int:
    return BASELINE.main(__file__, __doc__, argv)


if __name__ == "__main__":
    raise SystemExit(main())
