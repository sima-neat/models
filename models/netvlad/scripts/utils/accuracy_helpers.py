"""Provide accuracy.py with CLI parsing, Pittsburgh 30k listing IO, image prefetch, runner queue and report saving.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import model_report
import numpy as np
from PIL import Image

# Images decode on worker threads while the MPK runs. Pillow releases the GIL while decoding.
WORKERS = 4
PREFETCH = 8
PULL_TIMEOUT_MS = 120_000

Item = TypeVar("Item")
Loaded = TypeVar("Loaded")


class Listing(NamedTuple):
    """The test split's database and query image paths with their UTM positions, in the official order."""

    database: list[str]
    database_utm: np.ndarray
    queries: list[str]
    query_utm: np.ndarray


def parse_args(description: str, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="pitts30k-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument(
        "--limit", type=int, help="score a seeded sample of this many queries, against the whole database"
    )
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


def read_listing(dataset: Path, listing_file: str = "pitts30k_test.tsv") -> Listing:
    rows = [line.split("\t") for line in (dataset / listing_file).read_text(encoding="utf-8").splitlines()]
    split = {role: [row for row in rows if row[0] == role] for role in ("database", "query")}
    if not split["database"] or not split["query"] or len(rows) != len(split["database"]) + len(split["query"]):
        raise ValueError(f"{listing_file} must list database and query rows only")

    positions = {role: np.asarray([row[2:4] for row in items], dtype=np.float64) for role, items in split.items()}

    return Listing(
        database=[row[1] for row in split["database"]],
        database_utm=positions["database"],
        queries=[row[1] for row in split["query"]],
        query_utm=positions["query"],
    )


def max_image_size(dataset: Path, images_dir: str, names: Sequence[str], minimum: tuple[int, int]) -> tuple[int, int]:
    """Return the width and height needed for all images, starting at the model's default capacity."""
    max_width, max_height = minimum
    for name in names:
        with Image.open(dataset / images_dir / name) as source:
            width, height = source.size
        max_width = max(max_width, width)
        max_height = max(max_height, height)

    return max_width, max_height


class RunnerQueue:
    """Queues frames on the model's runner and returns each result with the image it belongs to.

    The runner returns results in push order, so each result belongs to the oldest frame in flight. The first push
    builds the runner, and leaving the `with` block closes it.
    """

    def __init__(self, model: Any, options: Any) -> None:
        self.model = model
        self.options = options
        self.in_flight: deque[tuple[tuple[int, str], Any]] = deque()
        self._runner: Any | None = None

    def __enter__(self) -> RunnerQueue:
        return self

    def __exit__(self, *_: object) -> None:
        if self._runner is not None:
            self._runner.close()

    @property
    def full(self) -> bool:
        return len(self.in_flight) == self.options.queue_depth

    def push(self, tensor: Any, record: tuple[int, str]) -> None:
        """Queue one frame. record is the image's (index, name)."""
        if self._runner is None:
            self._runner = self.model.build([tensor], run_options=self.options)

        if not self._runner.push([tensor]):
            raise RuntimeError(f"the runner rejected image {record[1]}")
        self.in_flight.append((record, tensor))

    def pull(self) -> tuple[tuple[int, str], Any]:
        """Return the oldest frame's record and result."""
        # Keep the frame tensor until its result arrives. The runner may still read it.
        sample = self._runner.pull(PULL_TIMEOUT_MS)
        record, _ = self.in_flight.popleft()
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for image {record[1]} within {PULL_TIMEOUT_MS} ms")

        return record, sample

    def close_input(self) -> None:
        if self._runner is not None:
            self._runner.close_input()


def prefetched(load: Callable[[Item], Loaded], items: Sequence[Item]) -> Iterator[Loaded]:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


def save_report(
    args: argparse.Namespace,
    recalls: dict[int, float],
    *,
    split: str,
    published: Sequence[int],
    evaluated: int,
    available: int,
    database_images: int,
    inference_seconds: float,
) -> None:
    """Save model-report.json and print the rounded recall map as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": {f"recall_at_{n}": recalls[n] for n in published},
                "split": split,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": {
                    "database_images": database_images,
                    "recall_at": {str(n): round(value, 4) for n, value in recalls.items()},
                    "inference_seconds": round(inference_seconds, 1),
                },
            },
        }
    )
    report.save(args.output)
    print(json.dumps({str(n): round(value, 4) for n, value in recalls.items()}))
