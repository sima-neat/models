"""Provide accuracy.py with command-line parsing, image prefetch, the runner queue, progress and the saved report.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import model_report
import numpy as np
from model_report import log
from PIL import Image

# Decode images on worker threads while Neat processes the queued frames.
WORKERS = 4
PREFETCH = 8
PULL_TIMEOUT_MS = 120_000


class RunnerQueue:
    """Queues frames on the model's runner and pairs each result with its ground truth.

    The runner returns results in push order, so each result belongs to the oldest frame in flight. The first push
    builds the runner, and leaving the `with` block closes it.
    """

    def __init__(self, model: Any, options: Any) -> None:
        self.model = model
        self.options = options
        self.in_flight: deque[tuple[str, np.ndarray, Any]] = deque()
        self._runner: Any | None = None

    def __enter__(self) -> RunnerQueue:
        return self

    def __exit__(self, *_: object) -> None:
        if self._runner is not None:
            self._runner.close()

    @property
    def full(self) -> bool:
        return len(self.in_flight) == self.options.queue_depth

    def push(self, tensor: Any, name: str, truth: np.ndarray) -> None:
        """Queue one frame. The name identifies it in errors, and pull returns its ground truth with the result."""
        if self._runner is None:
            self._runner = self.model.build([tensor], run_options=self.options)

        if not self._runner.push([tensor]):
            raise RuntimeError(f"the runner rejected {name}")
        self.in_flight.append((name, truth, tensor))

    def pull(self) -> tuple[list[Any], np.ndarray]:
        """Return the oldest frame's output tensors and ground truth."""
        # Keep the frame tensor until its result arrives. The runner may still read it.
        sample = self._runner.pull(PULL_TIMEOUT_MS)
        name, truth, _ = self.in_flight.popleft()
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for {name} within {PULL_TIMEOUT_MS} ms")

        return sample.tensors, truth

    def close_input(self) -> None:
        if self._runner is not None:
            self._runner.close_input()


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


def log_progress(count: int, total: int, started: float) -> None:
    if count == 1 or count % 250 == 0 or count == total:
        ms_per_image = (time.monotonic() - started) * 1000 / count
        log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")


def parse_args(
    argv: list[str] | None, description: str, dataset_id: str
) -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    def parse_dataset(value: str) -> Path:
        name, _, path = value.partition("=")
        if name != dataset_id or not path:
            raise argparse.ArgumentTypeError(f"--dataset must name {dataset_id}=<directory>")

        return Path(path)

    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", type=parse_dataset, required=True, help=f"{dataset_id}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="package resource directory (license only)")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")

    return parser, parser.parse_args(argv)


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def max_image_size(images: Sequence[Path], minimum: tuple[int, int]) -> tuple[int, int]:
    """Return the width and height needed for all images, starting at the model's input capacity."""
    max_width, max_height = minimum
    for image in images:
        with Image.open(image) as source:
            width, height = source.size
        max_width, max_height = max(max_width, width), max(max_height, height)

    return max_width, max_height


def save_report(
    args: argparse.Namespace,
    dataset_id: str,
    split: str,
    measured: dict[str, float],
    output_size: tuple[int, int],
    evaluated: int,
    available: int,
    inference_seconds: float,
) -> None:
    """Write model-report.json and print the rounded metrics as the last line on stdout."""
    output_width, output_height = output_size
    protocol = (
        "Neat preprocessing (512x512 stretch, ImageNet), single scale, native semantic decode to "
        f"{output_width}x{output_height}, nearest-neighbor resize to label size"
    )
    report = model_report.from_accuracy(
        {
            dataset_id: {
                "metrics": {"miou": measured["miou"]},
                "split": split,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": {
                    "pixel_accuracy": round(measured["pixel_accuracy"], 4),
                    "classes_present": measured["classes"],
                    "protocol": protocol,
                    "inference_seconds": round(inference_seconds, 1),
                },
            },
        }
    )
    report.save(args.output)

    rounded = {"miou": round(measured["miou"], 4), "pixel_accuracy": round(measured["pixel_accuracy"], 4)}
    print(json.dumps(rounded))
