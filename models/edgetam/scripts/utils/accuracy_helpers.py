"""EdgeTAM's accuracy support: CLI parsing, frame prefetching, DAVIS mask reading and report saving.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import argparse
import collections
import json
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import model_report
import numpy as np
from PIL import Image


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=path, for each component")
    parser.add_argument("--dataset", required=True, help="davis-2017-val=<extracted davis directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="package resource directory (license only)")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many sequences")
    args = parser.parse_args(argv)

    dataset_id, _, directory = args.dataset.partition("=")
    if dataset_id != "davis-2017-val" or not directory:
        parser.error("--dataset must be davis-2017-val=<extracted directory>")

    args.dataset_id = dataset_id
    args.dataset_dir = Path(directory)
    return args


def parse_mpks(values: list[str], components: Sequence[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(mpks) != len(values) or set(mpks) != set(components) or not all(mpks.values()):
        raise SystemExit(f"--mpk must name exactly <component>=<path> for {', '.join(components)}")
    return {name: Path(mpks[name]) for name in components}


def prefetched(load: Callable, items: Sequence, prefetch: int) -> Iterator:
    """Yield load(item) in order, keeping at most prefetch items in flight."""
    with ThreadPoolExecutor(1) as pool:
        pending = collections.deque(pool.submit(load, item) for item in items[:prefetch])
        for item in items[prefetch:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))
        while pending:
            yield pending.popleft().result()


def read_rgb(path: Path) -> np.ndarray:
    """Decode a frame to RGB as inference.py does."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise SystemExit(f"could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_object_ids(path: Path) -> np.ndarray:
    """A frame's palette annotation: 0 is background, value k is object k."""
    return np.asarray(Image.open(path))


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

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
