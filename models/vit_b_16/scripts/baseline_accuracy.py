r"""Score ViT-B/16's converted FP32 graph on ImageNet-2012 val2012 top-1 and top-5 accuracy.

From the repository root, with the conversion output in converted/:

    python -m pip install -e '.[dev]' -r models/vit_b_16/scripts/requirements-accuracy.txt

    python models/vit_b_16/scripts/baseline_accuracy.py \
        --model-dir converted --dataset imagenet-2012-val=/path/to/imagenet-2012-val --output results

Use the same images, preprocessing and class ranking as accuracy.py.
"""

from __future__ import annotations

import accuracy
from calibration import SIZE, preprocess_image
from model_report import imagenet_baseline, onnx_baseline


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    conditions = f"resize to {SIZE}x{SIZE} without crop, Pillow bilinear, mean and std 0.5"
    imagenet_baseline.score(args, accuracy, preprocess_image, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
