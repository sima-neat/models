r"""Score LightGlue SiMa's converted FP32 ONNX on yfcc100m-superpoint-open val with accuracy.py's pose scorer.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/lightglue_sima/scripts/requirements-accuracy.txt

    python models/lightglue_sima/scripts/baseline_accuracy.py \
        --model-dir converted --dataset yfcc100m-superpoint-open-val=/path/to/dataset --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's usable pairs, seeded draw and pose AUC, the stored SuperPoint Open keypoints and descriptors, and
calibration.py's input encoding and mutual matching, which infer() applies on the DevKit. Only the execution differs:
ONNX Runtime takes the inputs channels-first and returns the assignment transposed.
"""

from __future__ import annotations

import accuracy
import calibration
from model_report import lightglue_baseline


def main(argv: list[str] | None = None) -> int:
    return lightglue_baseline.main(__file__, __doc__, argv, accuracy, calibration, "SuperPoint Open")


if __name__ == "__main__":
    raise SystemExit(main())
