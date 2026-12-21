"""RF-DETR Seg Medium's accuracy support: the command line, image prefetch, runner queues and the saved report."""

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
from PIL import Image, UnidentifiedImageError

# Images decode on worker threads while the MPKs run, because Pillow releases the GIL while decoding.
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
    """Decode an original image to RGB with Pillow without applying EXIF orientation, matching COCO's annotations."""
    try:
        with Image.open(path) as source:
            image = np.asarray(source.convert("RGB"))
    except (OSError, UnidentifiedImageError) as error:
        raise SystemExit(f"could not read image: {path} ({error})") from None

    if image.shape[:2] != (record["height"], record["width"]):
        raise SystemExit(
            f"{path} is {image.shape[1]}x{image.shape[0]}, but its annotations say {record['width']}x{record['height']}"
        )

    return image


def coco_results(detections: list[dict], iou_type: str) -> list[dict]:
    """Return copies of the results with only the box or only the mask.

    COCO.loadRes takes each result's area from its box when it has one, which would sort masks into the
    small, medium and large ranges by box size.
    """
    dropped = "segmentation" if iou_type == "bbox" else "bbox"
    return [{key: value for key, value in result.items() if key != dropped} for result in detections]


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
