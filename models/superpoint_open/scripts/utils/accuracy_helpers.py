"""Provide accuracy.py with CLI parsing, HPatches sequence loading, prefetch and report saving.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import model_report
import numpy as np
from keypoints import HEIGHT, WIDTH, decode_image

# Decode the next RGB sequences while the model runs.
WORKERS = 4
PREFETCH = 8


def parse_args(description: str, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="hpatches-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many sequences")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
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


def load_sequence(
    directory: Path, targets: Sequence[int] = range(2, 7)
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Original RGB frames and their homographies from image 1, scaled to the model grid."""

    def image_and_scale(index: int) -> tuple[np.ndarray, np.ndarray]:
        image = decode_image((directory / f"{index}.ppm").read_bytes())
        height, width = image.shape[:2]

        return image, np.diag([WIDTH / width, HEIGHT / height, 1.0])

    reference, reference_scale = image_and_scale(1)
    pairs = []

    for index in targets:
        target, scale = image_and_scale(index)
        matrix = np.loadtxt(directory / f"H_1_{index}")
        pairs.append((target, scale @ matrix @ np.linalg.inv(reference_scale)))

    return reference, pairs


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight and dropping queued loads on early exit."""
    pool = ThreadPoolExecutor(WORKERS)

    try:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(cancel_futures=True)


def save_report(
    args: argparse.Namespace,
    metrics: dict[str, float],
    *,
    split: str,
    evaluated_samples: int,
    available_samples: int,
    keypoints_per_image: float,
    seconds: float,
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": metrics,
                "split": split,
                "evaluated_samples": evaluated_samples,
                "available_samples": available_samples,
                "details": {"keypoints_per_image": keypoints_per_image, "inference_seconds": round(seconds, 1)},
            }
        }
    )
    report.save(args.output)

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
