r"""Score DenseNet-169's converted FP32 graph on ImageNet-2012 val2012 top-1 and top-5 accuracy.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/densenet_169/scripts/requirements-accuracy.txt

    python models/densenet_169/scripts/baseline_accuracy.py \
        --model-dir converted --dataset imagenet-2012-val=/path/to/imagenet-2012-val --output results

It shares accuracy.py's images, Pillow resize and crop, and class ranking. The host normalizes the crop as Neat does on
the DevKit.
"""

from __future__ import annotations

import io

import accuracy
import numpy as np
from calibration import CROP, MEAN, SHORTEST_EDGE, STD
from model_report import imagenet_baseline, onnx_baseline, preproc
from PIL import Image


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    conditions = f"shorter side {SHORTEST_EDGE}, center crop {CROP}x{CROP}, Pillow bicubic, ImageNet normalization"
    imagenet_baseline.score(args, accuracy, preprocess_image, conditions)

    return 0


def preprocess_image(content: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(content)) as source:
        image = np.asarray(source.convert("RGB"))

    cropped = preproc.center_crop(image, SHORTEST_EDGE, CROP, interpolation="bicubic")

    return preproc.normalize(cropped, MEAN, STD)


if __name__ == "__main__":
    raise SystemExit(main())
