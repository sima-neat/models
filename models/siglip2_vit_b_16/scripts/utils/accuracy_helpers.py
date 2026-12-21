"""Provide accuracy.py with CLI parsing, prompt canonicalization, image decoding, prefetch, the runner queue and
report saving.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import string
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

# Images decode, resize and crop on worker threads while the MPK runs. Pillow and NumPy release the GIL.
WORKERS = 4
PREFETCH = 8


def parse_args(description: str, argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=<path>, for each component")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument(
        "--resources", type=Path, help="package root; text_encoder/tokenizer.json defaults to the MPK location"
    )
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be imagenet-2012-val=<extracted directory>")

    dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_id = dataset_id
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str], components: Sequence[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(values) != len(components) or set(mpks) != set(components) or not all(mpks.values()):
        raise SystemExit(f"--mpk must name exactly {' and '.join(f'{name}=<path>' for name in components)}")

    return {name: Path(path) for name, path in mpks.items()}


def load_verified_npz(path: Path, expected_sha256: str, *, error_message: str) -> dict[str, np.ndarray]:
    """Read a checksum-pinned .npz archive into memory."""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(error_message)

    with np.load(io.BytesIO(content), allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


def canonicalize(text: str, keep: str) -> str:
    """Big Vision text canonicalization: lowercase, replace underscores, strip punctuation except keep."""
    punctuation = str.maketrans("", "", string.punctuation)
    text = keep.join(part.translate(punctuation) for part in text.replace("_", " ").split(keep))

    return re.sub(r"\s+", " ", text.lower()).strip()


def decode_rgb(content: bytes) -> np.ndarray:
    """The image as HWC uint8 RGB, decoded with Pillow without applying its EXIF orientation."""
    with Image.open(io.BytesIO(content)) as source:
        return np.asarray(source.convert("RGB"))


class RunnerQueue:
    """Queues images on the image encoder's runner and pairs each result with the image it belongs to.

    The runner returns results in push order, so each result belongs to the oldest image in flight. The first push
    builds the runner, and leaving the `with` block closes it.
    """

    def __init__(self, encoder: Any, options: Any, timeout_ms: int) -> None:
        self.encoder = encoder
        self.options = options
        self.timeout_ms = timeout_ms
        self.in_flight: deque[tuple[str, list]] = deque()
        self._runner: Any | None = None

    def __enter__(self) -> RunnerQueue:
        return self

    def __exit__(self, *_: object) -> None:
        if self._runner is not None:
            self._runner.close()

    @property
    def full(self) -> bool:
        return len(self.in_flight) == self.options.queue_depth

    def push(self, inputs: list, name: str) -> None:
        if self._runner is None:
            self._runner = self.encoder.build(inputs, run_options=self.options)

        if not self._runner.push(inputs):
            raise RuntimeError(f"the image encoder rejected {name}")
        self.in_flight.append((name, inputs))

    def pull(self) -> tuple[str, Any]:
        """Return the oldest image's name and result."""
        # Keep the image's inputs until its result arrives. The runner may still read them.
        sample = self._runner.pull(self.timeout_ms)
        name, _ = self.in_flight.popleft()
        if sample is None or not sample.tensors:
            raise RuntimeError(f"the image encoder returned no output for {name} within {self.timeout_ms} ms")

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


def save_report(
    args: argparse.Namespace,
    metrics: dict[str, float],
    *,
    split: str,
    evaluated: int,
    available: int,
    inference_seconds: float,
    classes: int,
    templates_per_class: int,
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": metrics,
                "split": split,
                "evaluated_samples": evaluated,
                "available_samples": available,
                "details": {
                    "inference_seconds": round(inference_seconds, 1),
                    "classes": classes,
                    "templates_per_class": templates_per_class,
                    "text_reference": "compiled text encoder",
                },
            },
        }
    )
    report.save(args.output)

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
