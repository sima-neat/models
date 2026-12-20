r"""Score DETR ResNet-101's converted FP32 graph on COCO val2017.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/detr_resnet_101/scripts/requirements-accuracy.txt

    python models/detr_resnet_101/scripts/baseline_accuracy.py \
        --model-dir converted --dataset coco-2017-val=/path/to/coco --output results

For CUDA, use onnxruntime-gpu in place of the CPU onnxruntime package.
Use accuracy.py's image selection, RGB reader and COCO scorer, and DetrResnet101's default limits and unused
category IDs. OpenCV stretches the RGB image and NumPy applies ImageNet normalization.
The host applies softmax over all classes, selects one foreground label per query and scales
the sigmoid boxes to the image. As in the YOLO26 baseline, round the box origin and size
separately. Resampling and rounding can differ from native BoxDecode.
"""

from __future__ import annotations

import accuracy
import calibration
import surgery
from inference import DetrResnet101
from model_report import detr_baseline


def main(argv: list[str] | None = None) -> int:
    return detr_baseline.detr_main(__file__, __doc__, argv, DetrResnet101, accuracy, calibration, surgery)


if __name__ == "__main__":
    raise SystemExit(main())
