r"""Score ResNet-50's pinned FP32 source graph on ImageNet-2012 val2012 top-1 and top-5 accuracy.

From the repository root, with the pinned source fetched, whose directory holds model.onnx:

    python -m pip install -e '.[dev]' -r models/resnet_50/scripts/requirements-accuracy.txt

    source_dir="$(model-registry fetch models/resnet_50 --json | jq -r .root)"

    python models/resnet_50/scripts/baseline_accuracy.py \
        --model-dir "$source_dir" --dataset imagenet-2012-val=/path/to/imagenet-2012-val --output results

It shares accuracy.py's images and class ranking. calibration.py resizes, crops and normalizes them, because
model_report.preproc rounds a half-pixel crop offset to the even pixel and this checkpoint's processor rounds it down.
"""

from __future__ import annotations

import accuracy
from calibration import CROP, SHORTEST_EDGE, preprocess_image
from model_report import imagenet_baseline, onnx_baseline


def main(argv: list[str] | None = None) -> int:
    args = onnx_baseline.parse_args(__file__, __doc__, argv)

    conditions = f"shorter side {SHORTEST_EDGE}, center crop {CROP}x{CROP}, Pillow bicubic, ImageNet normalization"
    imagenet_baseline.score(args, accuracy, preprocess_image, conditions)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
