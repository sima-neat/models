"""Provide accuracy.py with CLI parsing, label loading, image prefetch, runner queuing, tiled similarity, progress, and
report saving.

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

# Images decode on worker threads while Neat processes the queued ones.
WORKERS = 8
PREFETCH = 2 * WORKERS
PULL_TIMEOUT_MS = 120_000


class RunnerQueue:
    """Queues images on the model's runner and pairs each result with the image it belongs to.

    The runner returns results in push order, so each result belongs to the oldest image in flight. The first push
    builds the runner, and leaving the `with` block closes it.
    """

    def __init__(self, model: Any, options: Any) -> None:
        self.model = model
        self.options = options
        self.in_flight: deque[tuple[str, Any]] = deque()
        self._runner: Any | None = None

    def __enter__(self) -> RunnerQueue:
        return self

    def __exit__(self, *_: object) -> None:
        if self._runner is not None:
            self._runner.close()

    @property
    def full(self) -> bool:
        return len(self.in_flight) == self.options.queue_depth

    def push(self, tensor: Any, name: str) -> None:
        if self._runner is None:
            self._runner = self.model.build([tensor], run_options=self.options)

        if not self._runner.push([tensor]):
            raise RuntimeError(f"the runner rejected {name}")
        self.in_flight.append((name, tensor))

    def pull(self) -> tuple[str, Any]:
        """Return the oldest image's name and result."""
        # Keep the image's tensor until its result arrives. The runner may still read it.
        sample = self._runner.pull(PULL_TIMEOUT_MS)
        name, _ = self.in_flight.popleft()
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for {name} within {PULL_TIMEOUT_MS} ms")

        return name, sample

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
    if count == 1 or count % 500 == 0 or count == total:
        ms_per_image = (time.monotonic() - started) * 1000 / count
        log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score every image of a seeded sample of classes, this many images")
    # The accuracy runner passes the package's resources, here only the license. The measurement reads none of them.
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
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


def validation_labels(dataset: Path, split: str, classes: int) -> dict[str, int]:
    """Each validation image's class index, from the extracted dataset's labels file."""
    labels = json.loads((dataset / "annotations" / f"labels_{split}.json").read_text(encoding="utf-8"))
    if len(labels["categories"]) != classes:
        raise ValueError(f"expected {classes} validation classes, found {len(labels['categories'])}")

    names = {image["id"]: f"{split}/{image['file_name']}" for image in labels["images"]}

    return {names[annotation["image_id"]]: annotation["category_id"] for annotation in labels["annotations"]}


def similarities(queries: np.ndarray, unit: np.ndarray, tile: int) -> np.ndarray:
    """The cosine similarity of each query with every image, computed one tile of images at a time."""
    result = np.empty((len(queries), len(unit)), dtype=np.float32)
    for start in range(0, len(unit), tile):
        result[:, start : start + tile] = np.einsum("ij,kj->ik", queries, unit[start : start + tile])

    return result


def save_report(args: argparse.Namespace, result: dict[str, Any]) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy({args.dataset_id: result})
    report.save(args.output)

    rounded = {name: round(value, 4) for name, value in result["metrics"].items()}
    print(json.dumps(rounded))
