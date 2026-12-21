"""Provide accuracy.py with CLI parsing, image prefetch, queued inference, and report saving for DenseNet-169.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import model_report
import numpy as np

# Images decode, resize and crop on worker threads while the MPK runs.
WORKERS = 8
PREFETCH = 2 * WORKERS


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
    model: Any, names: Sequence[str], inputs: Iterator[list], options: Any
) -> Iterator[tuple[str, np.ndarray]]:
    """Yield each image's name and logits in push order, with up to options.queue_depth images on the board at once.

    The class's configured model runs the tensors image_inputs() prepared, as infer() runs them. Each image's input
    tensors stay queued until its result arrives. The runner closes when the generator ends or is closed.
    """
    timeout_ms = model.INFERENCE_TIMEOUT_MS
    queued: deque[tuple[str, list]] = deque()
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
            if len(queued) == options.queue_depth:
                yield pull_oldest()

        if runner is not None:
            runner.close_input()
        while queued:
            yield pull_oldest()
    finally:
        if runner is not None:
            runner.close()


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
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


def save_report(
    args: argparse.Namespace,
    split: str,
    metrics: dict[str, float],
    evaluated: int,
    available: int,
    inference_seconds: float,
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": metrics,
                "split": split,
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


def validation_labels(dataset: Path, split: str, classes: int) -> dict[str, int]:
    """Each validation image's class index, from the extracted dataset's labels file."""
    labels = json.loads((dataset / "annotations" / f"labels_{split}.json").read_text(encoding="utf-8"))
    if len(labels["categories"]) != classes:
        raise ValueError(f"expected {classes} validation classes, found {len(labels['categories'])}")

    names = {image["id"]: f"{split}/{image['file_name']}" for image in labels["images"]}

    return {names[annotation["image_id"]]: annotation["category_id"] for annotation in labels["annotations"]}
