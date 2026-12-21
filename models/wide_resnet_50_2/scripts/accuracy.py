r"""Measure Wide ResNet-50-2 ImageNet top-1 and top-5 accuracy with its MPK on a Modalix board.

Run from /media/nvme/neat-tests/wide_resnet_50_2 on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/wide_resnet_50_2/scripts/accuracy.py \
        --mpk model=build/wide_resnet_50_2/w8a8/model/wide_resnet_50_2_w8a8_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

Evaluation protocol, from the pretrained_cfg in timm/wide_resnet50_2.tv2_in1k's config.json (test_input_size 224,
test_crop_pct 0.965, bilinear, ImageNet mean and standard deviation), the conditions of timm's published reference
score:

- Population: every labelled image of ImageNet-2012 val2012, one sample per image.
- Transform: decode to RGB with Pillow. On the CPU, resize the shorter side to 232 = 224 / 0.965 rounded down with
  Pillow's bilinear filter, truncating the longer side, and crop the center 224x224 with the offset rounded half to
  even, as calibration.py does. Neat normalizes the crop.
- Metrics: top-1 and top-5 accuracy over the 1,000 raw logits infer() returns, ties broken by the lower class index.
"""

# Copied from models/resnet_18/scripts/accuracy.py

from __future__ import annotations

import time
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import numpy as np
from calibration import VALIDATION_SPLIT, validation_labels
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from PIL import Image
from utils.accuracy_helpers import (
    parse_args,
    parse_mpks,
    prefetched,
    queued_logits,
    save_report,
)

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import WideResnet_50_2
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

# Images on the board at once. At the bound, the oldest result is pulled before the next push.
QUEUE_DEPTH = 4


def load_dataset(dataset: Path, limit: int | None) -> tuple[dict[str, int], list[str], int]:
    labels = validation_labels(dataset)
    available = sorted(labels)
    names = subset.sample(available, limit)

    return labels, names, len(available)


def predict(
    model: WideResnet_50_2, dataset: Path, names: Sequence[str], labels: dict[str, int]
) -> tuple[dict[str, float], float]:
    """Classify images in dataset order and accumulate top-1 and top-5 accuracy."""

    def load_inputs(name: str) -> list[pyneat.Tensor]:
        with Image.open(dataset / name) as source:
            return model.image_inputs(np.asarray(source.convert("RGB")))

    top1 = 0
    top5 = 0
    count = 0
    total = len(names)
    if not total:
        raise ValueError("no validation images to score")

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    started = time.monotonic()
    with (
        closing(prefetched(load_inputs, names)) as inputs,
        closing(queued_logits(model, names, inputs, options)) as results,
    ):
        for count, (name, logits) in enumerate(results, start=1):
            ranked = np.argsort(-logits, kind="stable")[:5]
            label = labels[name]
            top1 += int(ranked[0] == label)
            top5 += int(label in ranked)

            elapsed = time.monotonic() - started
            if count == 1 or count % 500 == 0 or count == total:
                ms_per_image = elapsed * 1000 / count
                log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    if count != total:
        raise RuntimeError(f"scored {count} of {total} images")

    metrics = {
        "top1_accuracy": top1 / total,
        "top5_accuracy": top5 / total,
    }

    return metrics, elapsed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, __doc__)
    mpk = parse_mpks(args.mpk)

    labels, names, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("wide_resnet_50_2", {"model": mpk}) as model_package_dir,
        WideResnet_50_2(model_package_dir) as model,
    ):
        metrics, inference_seconds = predict(model, args.dataset_dir, names, labels)

    save_report(args, VALIDATION_SPLIT, metrics, len(names), available, inference_seconds)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
