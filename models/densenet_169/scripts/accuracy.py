r"""Measure DenseNet-169 ImageNet top-1 and top-5 accuracy with its MPK on a Modalix board.

Run from /media/nvme/neat-tests/densenet_169 on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/densenet_169/scripts/accuracy.py \
        --mpk model=build/densenet_169/w8a8/model/densenet_169_w8a8_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

Evaluation protocol, from the pretrained_cfg in timm/densenet169.tv_in1k's config.json (input 224, crop_pct 0.875,
bicubic, ImageNet mean and standard deviation), the conditions of timm's published reference score:

- Population: every labelled image of ImageNet-2012 val2012, one sample per image.
- Transform: decode to RGB with Pillow. On the CPU, resize the shorter side to 256 = 224 / 0.875 with Pillow's bicubic
  filter, truncating the longer side, and crop the center 224x224 with the offset rounded half to even, as
  calibration.py does. Neat normalizes the crop.
- Metrics: top-1 and top-5 accuracy over the 1,000 raw logits infer() returns, ties broken by the lower class index.
"""

# Copied from models/densenet_121/scripts/accuracy.py

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import model_report
import numpy as np
from calibration import CLASSES
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from PIL import Image

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import Densenet169
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

# Images decode, resize and crop on worker threads while the MPK runs.
WORKERS = 8
PREFETCH = 2 * WORKERS
# Images on the board at once. At the bound, the oldest result is pulled before the next push.
QUEUE_DEPTH = 4

# imagenet-2012/val holds val2012/<image> with annotations/labels_val2012.json, whose category IDs
# are the ImageNet class indices.
VALIDATION_SPLIT = "val2012"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def validation_labels(dataset: Path) -> dict[str, int]:
    """Each validation image's class index, from the extracted dataset's labels file."""
    labels = json.loads((dataset / "annotations" / f"labels_{VALIDATION_SPLIT}.json").read_text(encoding="utf-8"))
    if len(labels["categories"]) != CLASSES:
        raise ValueError(f"expected {CLASSES} validation classes, found {len(labels['categories'])}")

    names = {image["id"]: f"{VALIDATION_SPLIT}/{image['file_name']}" for image in labels["images"]}

    return {names[annotation["image_id"]]: annotation["category_id"] for annotation in labels["annotations"]}


def load_dataset(dataset: Path, limit: int | None) -> tuple[dict[str, int], list[str], int]:
    labels = validation_labels(dataset)
    available = sorted(labels)
    names = subset.sample(available, limit)

    return labels, names, len(available)


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


def queued_logits(model: Densenet169, names: Sequence[str], inputs: Iterator[list]) -> Iterator[tuple[str, np.ndarray]]:
    """Yield each image's name and logits in push order, with up to QUEUE_DEPTH images on the board at once.

    The class's configured model runs the tensors image_inputs() prepared, as infer() runs them. Each image's input
    tensors stay queued until its result arrives. The runner closes when the generator ends or is closed.
    """
    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH
    timeout_ms = model.INFERENCE_TIMEOUT_MS
    queued: deque[tuple[str, list[pyneat.Tensor]]] = deque()
    runner = None
    pulled = 0

    def pull_oldest() -> tuple[str, np.ndarray]:
        nonlocal pulled
        name = queued[0][0]
        # Core's pull returns no tensors both on a timeout and at the end of the stream.
        sample = runner.pull(timeout_ms)
        if sample is None or not sample.tensors:
            pushed = pulled + len(queued)
            raise RuntimeError(f"no result for {name} within {timeout_ms} ms: {pulled} of {pushed} images returned")

        queued.popleft()
        pulled += 1

        return name, model.logits(sample.tensors)

    try:
        for name, tensors in zip(names, inputs, strict=True):
            if runner is None:
                runner = model.model.build(tensors, run_options=options)
            if not runner.push(tensors):
                raise RuntimeError(f"the model rejected {name}")

            queued.append((name, tensors))
            if len(queued) == QUEUE_DEPTH:
                yield pull_oldest()

        if runner is not None:
            runner.close_input()
        while queued:
            yield pull_oldest()
    finally:
        if runner is not None:
            runner.close()


def predict(
    model: Densenet169, dataset: Path, names: Sequence[str], labels: dict[str, int]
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

    started = time.monotonic()
    with (
        closing(prefetched(load_inputs, names)) as inputs,
        closing(queued_logits(model, names, inputs)) as results,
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


def save_report(
    args: argparse.Namespace, metrics: dict[str, float], evaluated: int, available: int, inference_seconds: float
) -> None:
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": metrics,
                "split": VALIDATION_SPLIT,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": {"inference_seconds": round(inference_seconds, 1)},
            },
        }
    )
    report.save(args.output)

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    rounded = {name: round(value, 4) for name, value in measured.items()}
    print(json.dumps(rounded))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpk = parse_mpks(args.mpk)

    labels, names, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("densenet_169", {"model": mpk}) as model_package_dir,
        Densenet169(model_package_dir) as model,
    ):
        metrics, inference_seconds = predict(model, args.dataset_dir, names, labels)

    save_report(args, metrics, len(names), available, inference_seconds)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
