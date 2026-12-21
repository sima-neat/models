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
- Transform: decode to RGB with Pillow. Neat resizes the shorter side to 232 = 224 / 0.965 rounded down with an
  antialiased bilinear filter, truncating the longer side, crops the center 224x224 with the offset rounded half to
  even, and normalizes. The three images longer than 4096 pixels, Neat's limit, are halved first.
- Metrics: top-1 and top-5 accuracy over the 1,000 raw logits infer() returns, ties broken by the lower class index.
"""

# Copied from models/resnet_18/scripts/accuracy.py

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
from calibration import VALIDATION_SPLIT, validation_labels
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from PIL import Image

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import WideResnet_50_2
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

# Images decode on worker threads while Neat processes the queued ones.
WORKERS = 4
PREFETCH = 8
# Images on the board at once. At the bound, the oldest result is pulled before the next push.
QUEUE_DEPTH = 4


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


def queued_logits(
    model: WideResnet_50_2, names: Sequence[str], inputs: Iterator[pyneat.Tensor]
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield each image's name and logits in push order, with up to QUEUE_DEPTH images on the board at once.

    The class's configured model runs the tensors frame_tensor() made, as infer() runs them. Each image's tensor stays
    queued until its result arrives. The runner closes when the generator ends or is closed.
    """
    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH
    timeout_ms = model.INFERENCE_TIMEOUT_MS
    queued: deque[tuple[str, pyneat.Tensor]] = deque()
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
        for name, tensor in zip(names, inputs, strict=True):
            if runner is None:
                runner = model.model.build([tensor], run_options=options)
            if not runner.push([tensor]):
                raise RuntimeError(f"the model rejected {name}")

            queued.append((name, tensor))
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
    model: WideResnet_50_2, dataset: Path, names: Sequence[str], labels: dict[str, int]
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

    started = time.monotonic()
    with (
        closing(prefetched(load_tensor, names)) as inputs,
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
        model_package("wide_resnet_50_2", {"model": mpk}) as model_package_dir,
        WideResnet_50_2(
            model_package_dir,
            max_frame_width=WideResnet_50_2.MAX_SOURCE_SIDE,
            max_frame_height=WideResnet_50_2.MAX_SOURCE_SIDE,
        ) as model,
    ):
        metrics, inference_seconds = predict(model, args.dataset_dir, names, labels)

    save_report(args, metrics, len(names), available, inference_seconds)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
