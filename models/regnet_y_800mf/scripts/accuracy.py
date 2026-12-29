"""Measure RegNetY-800MF ImageNet top-1 and top-5 accuracy with its MPK on a Modalix board.

See docs/getting-started.md for DevKit setup and commands.

Evaluation protocol, from the pretrained_cfg in timm/regnety_008_tv.tv2_in1k's config.json (input 224, crop_pct 0.965,
bicubic, ImageNet mean and standard deviation), the conditions of timm's published reference score:

- Population: every labelled image of ImageNet-2012 val2012, one sample per image.
- Transform: decode to RGB with Pillow. On the CPU, resize the shorter side to 232 (224 / 0.965, rounded down) with
  Pillow's bicubic filter, truncating the longer side, and crop the center 224x224 with the offset rounded half to even,
  as calibration.py does. Neat normalizes the crop.
- Metrics: top-1 and top-5 accuracy over the 1,000 raw logits infer() returns, ties broken by the lower class index.
"""

# Copied from models/regnet_y_400mf/scripts/accuracy.py

from __future__ import annotations

import time
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import numpy as np
from calibration import CLASSES
from model_inputs import subset
from model_inputs.package import model_package
from model_report.accuracy import (
    RunnerQueue,
    log_progress,
    parse_accuracy_args,
    parse_mpk,
    prefetched,
    save_accuracy_report,
)
from PIL import Image
from utils.accuracy_helpers import validation_labels

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import RegnetY800mf
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

# Images on the board at once. At the bound, the oldest result is pulled before the next push.
QUEUE_DEPTH = 4

# imagenet-2012/val holds val2012/<image> with annotations/labels_val2012.json, whose category IDs
# are the ImageNet class indices.
VALIDATION_SPLIT = "val2012"


def load_dataset(dataset: Path, limit: int | None) -> tuple[dict[str, int], list[str], int]:
    labels = validation_labels(dataset, VALIDATION_SPLIT, CLASSES)
    available = sorted(labels)
    names = subset.sample(available, limit)

    return labels, names, len(available)


def predict(
    model: RegnetY800mf, dataset: Path, names: Sequence[str], labels: dict[str, int]
) -> tuple[dict[str, float], float]:
    def load_inputs(name: str) -> list[pyneat.Tensor]:
        with Image.open(dataset / name) as source:
            return model.image_inputs(np.asarray(source.convert("RGB")))

    def collect() -> None:
        nonlocal count, top1, top5
        name, sample = queue.pull()
        logits = model.logits(sample.tensors)
        ranked = np.argsort(-logits, kind="stable")[:5]
        label = labels[name]
        count += 1
        top1 += int(ranked[0] == label)
        top5 += int(label in ranked)
        log_progress(count, total, started, every=500)

    top1 = 0
    top5 = 0
    count = 0
    total = len(names)
    if not total:
        raise ValueError("no validation images to score")

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    started = time.monotonic()
    with RunnerQueue(model.model, options, timeout_ms=model.INFERENCE_TIMEOUT_MS) as queue:
        with closing(prefetched(load_inputs, names)) as inputs:
            for name, tensors in zip(names, inputs, strict=True):
                if queue.full:
                    collect()
                queue.push(tensors, name)

        queue.close_input()
        while queue.in_flight:
            collect()

    elapsed = time.monotonic() - started
    if count != total:
        raise RuntimeError(f"scored {count} of {total} images")

    metrics = {
        "top1_accuracy": top1 / total,
        "top5_accuracy": top5 / total,
    }

    return metrics, elapsed


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpk = parse_mpk(args.mpk)

    labels, names, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("regnet_y_800mf", {"model": mpk}) as model_package_dir,
        RegnetY800mf(model_package_dir) as model,
    ):
        metrics, inference_seconds = predict(model, args.dataset_dir, names, labels)

    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split=VALIDATION_SPLIT,
        evaluated_samples=len(names),
        available_samples=available,
        details={"inference_seconds": round(inference_seconds, 1)},
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
