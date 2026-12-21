"""Provide accuracy.py with CLI parsing, image prefetch, the runner queue, progress, mask run lengths, COCO stats and
the saved report.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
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


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


class RunnerQueue:
    """Queues frames on the model's runner and pairs each result with the image it belongs to.

    The runner returns results in push order, so each result belongs to the oldest frame in flight. The first push
    builds the runner, and leaving the `with` block closes it.
    """

    def __init__(self, model: Any, options: Any) -> None:
        self.model = model
        self.options = options
        self.in_flight: deque[tuple[dict, Any]] = deque()
        self._runner: Any | None = None

    def __enter__(self) -> RunnerQueue:
        return self

    def __exit__(self, *_: object) -> None:
        if self._runner is not None:
            self._runner.close()

    @property
    def full(self) -> bool:
        return len(self.in_flight) == self.options.queue_depth

    def push(self, tensor: Any, record: dict) -> None:
        if self._runner is None:
            self._runner = self.model.build([tensor], run_options=self.options)

        if not self._runner.push([tensor]):
            raise RuntimeError(f"the runner rejected image {record['id']}")
        self.in_flight.append((record, tensor))

    def pull(self) -> tuple[dict, Any]:
        """Return the oldest frame's image record and result."""
        # Keep the frame tensor until its result arrives. The runner may still read it.
        sample = self._runner.pull(PULL_TIMEOUT_MS)
        record, _ = self.in_flight.popleft()
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for image {record['id']} within {PULL_TIMEOUT_MS} ms")

        return record, sample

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


def run_lengths(region: np.ndarray, top: int, left: int, height: int, width: int) -> list[int]:
    """Uncompressed COCO RLE counts (column-major, background first) of an image that is zero outside region."""
    padded = np.zeros(region.shape[1] * height + 2, dtype=bool)
    padded[1:-1].reshape(region.shape[1], height)[:, top : top + region.shape[0]] = region.T
    changes = np.flatnonzero(padded[1:] != padded[:-1]) + left * height

    # A run that reaches the last pixel already ends at width * height.
    if not changes.size or changes[-1] < width * height:
        changes = np.append(changes, width * height)

    return np.diff(changes, prepend=0).tolist()


def coco_stats(scorer: Any, metrics: Mapping[str, str], max_detections: Sequence[int]) -> dict[str, float]:
    """Return every declared metric by its COCOeval label. COCOeval reports -1 for an empty object-size range."""
    if list(scorer.params.maxDets) != list(max_detections):
        raise ValueError(f"expected COCOeval maxDets {list(max_detections)}, got {scorer.params.maxDets}")

    labelled = scorer.stats_as_dict
    stats = {name: float(labelled[label]) for name, label in metrics.items()}

    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth objects to score for: {', '.join(empty)}")

    return stats


def save_report(
    args: argparse.Namespace,
    metrics: dict[str, float],
    *,
    split: str,
    evaluated_samples: int,
    available_samples: int,
    detections: int,
    inference_seconds: float,
    scoring_seconds: float,
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": metrics,
                "split": split,
                "evaluated_samples": evaluated_samples,
                "available_samples": available_samples,
                "details": {
                    "detections": detections,
                    "inference_seconds": round(inference_seconds, 1),
                    "scoring_seconds": round(scoring_seconds, 1),
                },
            }
        }
    )
    report.save(args.output)

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    rounded = {name: round(value, 4) for name, value in measured.items()}
    print(json.dumps(rounded))
