r"""Score RF-DETR Seg Medium's converted FP32 backbone and decoder on COCO val2017 masks and boxes.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/rf_detr_seg_medium/scripts/requirements-accuracy.txt

    python models/rf_detr_seg_medium/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader, COCO results and mask and box scorer, and RfDetrSegMedium's Pillow
stretch with ImageNet normalization, proposal selection and box and mask decoding with its default limits, as infer()
runs them. ONNX Runtime runs the backbone and decoder in FP32.
"""

from __future__ import annotations

import accuracy
import surgery
from inference import RfDetrSegMedium
from model_report import detr_baseline


def main(argv: list[str] | None = None) -> int:
    return detr_baseline.rf_detr_seg_main(__file__, __doc__, argv, RfDetrSegMedium, accuracy, surgery)


if __name__ == "__main__":
    raise SystemExit(main())
