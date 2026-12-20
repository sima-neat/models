r"""Score RF-DETR Large's converted FP32 backbone and decoder on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/rf_detr_large/scripts/requirements-accuracy.txt

    python models/rf_detr_large/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader and COCO scorer, and RfDetrLarge's proposal selection
and box decoding with its default limits. OpenCV's bilinear stretch and NumPy's ImageNet normalization stand in
for Neat's preprocessing, so resize rounding can differ from the DevKit. The two sessions exchange NumPy arrays
where infer() copies the backbone outputs to the decoder.
"""

from __future__ import annotations

import accuracy
import calibration
import surgery
from inference import RfDetrLarge
from model_report import detr_baseline


def main(argv: list[str] | None = None) -> int:
    return detr_baseline.rf_detr_main(__file__, __doc__, argv, RfDetrLarge, accuracy, calibration, surgery)


if __name__ == "__main__":
    raise SystemExit(main())
