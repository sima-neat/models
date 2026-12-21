r"""Measure ViT-B/16 ImageNet top-1 and top-5 accuracy with its MPK on a Modalix board.

Run from /media/nvme/neat-tests/vit_b_16 on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/vit_b_16/scripts/accuracy.py \
        --mpk model=build/vit_b_16/w8a16/model/vit_b_16_w8a16_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

Evaluation protocol, from the checkpoint's preprocessor_config.json (a 224x224 bilinear resize, rescale by 1/255, mean
and standard deviation 0.5) and Google's ViT-B/16 -224 evaluation at 224x224, the conditions of the reference score in
model.yaml:

- Population: every labelled image of ImageNet-2012 val2012, one sample per image.
- Transform: decode to RGB with Pillow. Neat resizes straight to 224x224 with bilinear interpolation, without
  keeping the aspect ratio or cropping, and normalizes to [-1, 1]. The three images longer than 4096 pixels, Neat's
  limit, are halved first.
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
    from inference import VitB16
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
    model: VitB16, dataset: Path, names: Sequence[str], labels: dict[str, int]
) -> tuple[dict[str, float], float]:
    """Classify images in dataset order and accumulate top-1 and top-5 accuracy."""

    def load_tensor(name: str) -> pyneat.Tensor:
        with Image.open(dataset / name) as source:
            return model.frame_tensor(np.asarray(source.convert("RGB")))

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
        closing(prefetched(load_tensor, names)) as inputs,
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
        model_package("vit_b_16", {"model": mpk}) as model_package_dir,
        VitB16(
            model_package_dir,
            max_frame_width=VitB16.MAX_SOURCE_SIDE,
            max_frame_height=VitB16.MAX_SOURCE_SIDE,
        ) as model,
    ):
        metrics, inference_seconds = predict(model, args.dataset_dir, names, labels)

    save_report(args, VALIDATION_SPLIT, metrics, len(names), available, inference_seconds)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
