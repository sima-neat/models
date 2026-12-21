"""Provide accuracy.py with CLI parsing, resizing, image prefetch, runner queue, progress logging and reporting.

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

# Decode images on worker threads while Neat processes the queued frames.
WORKERS = 4
PREFETCH = 8
PULL_TIMEOUT_MS = 120_000


def parse_args(argv: list[str] | None, description: str | None, dataset: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help=f"{dataset}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    args.dataset_id, _, directory = args.dataset.partition("=")
    if args.dataset_id != dataset or not directory:
        parser.error(f"--dataset must name {dataset}=<extracted directory>")
    args.dataset_dir = Path(directory)

    return args


def parse_mpks(values: list[str]) -> Path:
    mpks = [value.split("=", 1) for value in values]
    if len(mpks) != 1 or len(mpks[0]) != 2 or mpks[0][0] != "model" or not mpks[0][1]:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks[0][1])


def resize_align_corners(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Bilinear resize with align_corners=True, as the authors' inference interpolates the prediction."""
    rows = np.linspace(0, image.shape[0] - 1, height)
    columns = np.linspace(0, image.shape[1] - 1, width)
    top = np.floor(rows).astype(np.int64)
    left = np.floor(columns).astype(np.int64)
    bottom = np.minimum(top + 1, image.shape[0] - 1)
    right = np.minimum(left + 1, image.shape[1] - 1)
    down = (rows - top)[:, None]
    across = (columns - left)[None, :]
    upper = image[top][:, left] * (1 - across) + image[top][:, right] * across
    lower = image[bottom][:, left] * (1 - across) + image[bottom][:, right] * across
    return upper * (1 - down) + lower * down


def log_progress(count: int, total: int, started: float) -> None:
    if count == 1 or count % 100 == 0 or count == total:
        log(f"{count}/{total} images, {(time.monotonic() - started) / count * 1000:.0f} ms/image")


def save_report(
    output: Path,
    dataset_id: str,
    metrics: dict[str, float],
    *,
    split: str,
    evaluated: int,
    available: int,
    details: dict[str, Any],
) -> None:
    """Write model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            dataset_id: {
                "metrics": metrics,
                "split": split,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": details,
            },
        }
    )
    report.save(output)

    measured = report.document["datasets"][dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))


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
