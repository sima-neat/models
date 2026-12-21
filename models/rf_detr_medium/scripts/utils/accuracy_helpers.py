"""RF-DETR Medium's accuracy support: the command line, image prefetch, runner queues and the saved report."""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import model_report
import numpy as np
from model_report import log

# Decode images on worker threads while Neat processes the previous frames.
WORKERS = 4
PREFETCH = 8


class RunnerQueue:
    """Queues one component's inputs on its own runner and pairs each result with the image it belongs to.

    A runner returns results in push order, so each result belongs to the oldest image in flight. The first push
    builds the runner, and leaving the `with` block closes it.
    """

    def __init__(self, name: str, component: Any, options: Any, timeout_ms: int) -> None:
        self.name = name
        self.component = component
        self.options = options
        self.timeout_ms = timeout_ms
        self.in_flight: deque[tuple[dict, list]] = deque()
        self._runner: Any | None = None

    def __enter__(self) -> RunnerQueue:
        return self

    def __exit__(self, *_: object) -> None:
        if self._runner is not None:
            self._runner.close()

    @property
    def full(self) -> bool:
        return len(self.in_flight) == self.options.queue_depth

    def push(self, inputs: list, record: dict) -> None:
        if self._runner is None:
            self._runner = self.component.build(inputs, run_options=self.options)

        if not self._runner.push(inputs):
            raise RuntimeError(f"the {self.name} rejected image {record['id']}")
        # Keep the inputs until their result arrives: the runner may still read them.
        self.in_flight.append((record, inputs))

    def pull(self) -> tuple[dict, Any]:
        """Return the oldest image's record and its result, and release its inputs."""
        record, _ = self.in_flight.popleft()
        sample = self._runner.pull(self.timeout_ms)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no {self.name} result for image {record['id']} within {self.timeout_ms} ms")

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


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for backbone and decoder")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    args.dataset_id, _, dataset_dir = args.dataset.partition("=")
    if not args.dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(values) != 2 or not mpks.get("backbone") or not mpks.get("decoder"):
        raise SystemExit("--mpk must name exactly backbone=<path> and decoder=<path>")

    return {name: Path(path) for name, path in mpks.items()}


def read_rgb(path: Path, record: dict) -> np.ndarray:
    """Decode an original image to RGB as inference.py does, ignoring EXIF orientation like COCO's annotations."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")

    if image.shape[:2] != (record["height"], record["width"]):
        raise SystemExit(
            f"{path} is {image.shape[1]}x{image.shape[0]}, but its annotations say {record['width']}x{record['height']}"
        )

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def coco_rows(boxes: np.ndarray, image_id: int) -> np.ndarray:
    """Convert float32 [x1, y1, x2, y2, score, class_id] boxes into COCO result rows."""
    x1, y1, x2, y2, scores, labels = boxes.T
    ids = np.full(len(boxes), image_id)

    return np.stack([ids, x1, y1, x2 - x1, y2 - y1, scores, labels], axis=1)


def coco_stats(scorer: Any, metrics: dict[str, str], max_detections: list[int]) -> dict[str, float]:
    """Return every declared metric by its COCOeval label. COCOeval reports -1 for an empty object-size range."""
    if list(scorer.params.maxDets) != max_detections:
        raise ValueError(f"expected COCOeval maxDets {max_detections}, got {scorer.params.maxDets}")

    labelled = scorer.stats_as_dict
    stats = {name: float(labelled[label]) for name, label in metrics.items()}

    empty = [name for name, value in stats.items() if value < 0]
    if empty:
        raise SystemExit(f"no ground-truth objects to score for: {', '.join(empty)}")

    return stats


def save_report(
    args: argparse.Namespace, split: str, stats: dict[str, float], evaluated: int, available: int, details: dict
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": stats,
                "split": split,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": details,
            }
        }
    )
    report.save(args.output)

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    rounded = {name: round(value, 4) for name, value in measured.items()}
    print(json.dumps(rounded))
