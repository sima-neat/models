"""Provide accuracy.py with dataset/pair parsing, pixel unmapping, CLI parsing, runner queue, scoring and reporting.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import model_report
import numpy as np
from calibration import IMAGE_HEIGHT, IMAGE_WIDTH, Pair, pairs_file
from model_report import log

PULL_TIMEOUT_MS = 120_000
# A pairs line: both image names, both rotations, both 3x3 intrinsics and the 4x4 pose from image 0 to image 1.
PAIR_FIELDS = 38


@dataclass(frozen=True)
class Image:
    """An image's original size and the quarter turns its SuperPoint input was rotated by."""

    width: int
    height: int
    rotation: int


@dataclass(frozen=True)
class GroundTruth:
    """A pair's ground truth: each image's intrinsics, at its original size, and the pose from image 0 to image 1."""

    intrinsics0: np.ndarray
    intrinsics1: np.ndarray
    pose: np.ndarray


def read_images(root: Path) -> dict[str, Image]:
    images = {}
    for line in (root / "annotations" / "images.txt").read_text(encoding="utf-8").splitlines():
        name, width, height, rotation, _ = line.split()
        images[name] = Image(int(width), int(height), int(rotation) % 4)
    return images


def read_ground_truth(root: Path) -> dict[Pair, GroundTruth]:
    truths = {}
    for line in pairs_file(root).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != PAIR_FIELDS:
            raise ValueError(f"a pairs line has {len(fields)} fields, expected {PAIR_FIELDS}: {line[:80]}")
        # images.txt holds each image's rotation, while the ground truth is for the unrotated images.
        values = np.asarray(fields[4:], np.float64)
        truths[Pair(fields[0], fields[1])] = GroundTruth(
            values[:9].reshape(3, 3), values[9:18].reshape(3, 3), values[18:].reshape(4, 4)
        )
    return truths


def original_pixels(keypoints: np.ndarray, image: Image) -> np.ndarray:
    """Keypoints in pixels of SuperPoint's 640x480 input, in pixels of the original image. The input is the image
    stretched to 640x480, or for an odd number of quarter turns to 480x640, then turned as numpy's rot90 turns it; the
    turns are undone before the stretch."""
    x, y = keypoints[:, 0], keypoints[:, 1]
    width, height = (IMAGE_HEIGHT, IMAGE_WIDTH) if image.rotation % 2 else (IMAGE_WIDTH, IMAGE_HEIGHT)
    if image.rotation == 1:
        x, y = width - 1 - y, x
    elif image.rotation == 2:
        x, y = width - 1 - x, height - 1 - y
    elif image.rotation == 3:
        x, y = y, height - 1 - x
    return np.stack([x * image.width / width, y * image.height / height], 1)


class RunnerQueue:
    """Queues pairs on the matcher's runner and returns each output with the pair it belongs to.

    The runner returns outputs in push order, so each output belongs to the oldest pair in flight. The first push
    builds the runner, and leaving the `with` block closes it.
    """

    def __init__(self, model: Any, options: Any) -> None:
        self.model = model
        self.options = options
        self.in_flight: deque[tuple[tuple, list]] = deque()
        self._runner: Any | None = None

    def __enter__(self) -> RunnerQueue:
        return self

    def __exit__(self, *_: object) -> None:
        if self._runner is not None:
            self._runner.close()

    @property
    def full(self) -> bool:
        return len(self.in_flight) == self.options.queue_depth

    def push(self, tensors: list, record: tuple) -> None:
        """Queue one pair's input tensors. record is (pair, keypoints)."""
        if self._runner is None:
            self._runner = self.model.build(tensors, run_options=self.options)

        if not self._runner.push(tensors):
            pair = record[0]
            raise RuntimeError(f"the runner rejected pair {pair.name0} {pair.name1}")
        self.in_flight.append((record, tensors))

    def pull(self) -> tuple[tuple, Any]:
        """Return the oldest pair's record and output."""
        # Keep the input tensors until their output arrives. The runner may still read them.
        sample = self._runner.pull(PULL_TIMEOUT_MS)
        record, _ = self.in_flight.popleft()
        if sample is None or not sample.tensors:
            pair = record[0]
            raise RuntimeError(f"no output for pair {pair.name0} {pair.name1} within {PULL_TIMEOUT_MS} ms")

        return record, sample

    def close_input(self) -> None:
        if self._runner is not None:
            self._runner.close_input()


def scored(score: Callable, items: Iterable[tuple], workers: int) -> Iterator:
    """Yield score(*item) in item order. Worker threads score earlier items while the caller produces the next one."""
    with ThreadPoolExecutor(workers) as scorers:
        pending = deque()
        for item in items:
            pending.append(scorers.submit(score, *item))

            # Bound the number of items held in memory when the scorers fall behind.
            if len(pending) > 2 * workers:
                yield pending.popleft().result()

        while pending:
            yield pending.popleft().result()


def log_progress(count: int, total: int, started: float) -> None:
    if count == 1 or count % 500 == 0 or count == total:
        ms_per_pair = (time.monotonic() - started) * 1000 / count
        log(f"{count}/{total} pairs, {ms_per_pair:.0f} ms/pair")


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def parse_args(argv: list[str] | None, description: str, dataset_help: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help=dataset_help)
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many usable pairs")
    args = parser.parse_args(argv)

    args.dataset_id, _, directory = args.dataset.partition("=")
    if not args.dataset_id or not directory:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_dir = Path(directory)

    return args


def save_report(
    args: argparse.Namespace,
    metrics: dict[str, float],
    *,
    split: str,
    evaluated_samples: int,
    available_samples: int,
    details: dict,
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": metrics,
                "split": split,
                "evaluated_samples": evaluated_samples,
                "available_samples": available_samples,
                "details": details,
            }
        }
    )
    report.save(args.output)

    print(json.dumps({name: round(value, 4) for name, value in metrics.items()}))
