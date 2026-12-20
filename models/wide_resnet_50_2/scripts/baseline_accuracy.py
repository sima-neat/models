r"""Score Wide ResNet-50-2's converted FP32 graph on ImageNet-2012 val2012 top-1 and top-5 accuracy.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/wide_resnet_50_2/scripts/requirements-accuracy.txt

    python models/wide_resnet_50_2/scripts/baseline_accuracy.py \
        --model-dir converted --dataset imagenet-2012-val=/path/to/imagenet-2012-val --output results

Use the same images, preprocessing and class ranking as accuracy.py.
"""

from __future__ import annotations

import accuracy
from calibration import CROP, SHORTEST_EDGE, preprocess_image
from model_report import imagenet_baseline, onnx_baseline


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    conditions = f"shorter side {SHORTEST_EDGE}, center crop {CROP}x{CROP}, Pillow bilinear, ImageNet normalization"
    imagenet_baseline.score(args, accuracy, preprocess_image, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
