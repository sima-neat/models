"""Provide accuracy.py with CLI parsing, prompt I/O, image prefetch, the runner queue, progress, COCO formatting and
the saved report.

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
from model_inputs.package import runtime_directory
from model_report import log

COMPONENTS = ("text_encoder", "detector")
# Decode and letterbox images on worker threads while Neat processes the queued ones.
WORKERS = 4
PREFETCH = 8


class RunnerQueue:
    """Queues prepared inputs on one component's runner and pairs each result with the image it belongs to.

    The runner returns results in push order, so each result belongs to the oldest input in flight. The first push
    builds the runner, and leaving the `with` block closes it.
    """

    def __init__(self, component: Any, options: Any, timeout_ms: int) -> None:
        self.component = component
        self.options = options
        self.timeout_ms = timeout_ms
        self.in_flight: deque[tuple[str, Any, list]] = deque()
        self._runner: Any | None = None

    def __enter__(self) -> RunnerQueue:
        return self

    def __exit__(self, *_: object) -> None:
        if self._runner is not None:
            self._runner.close()

    @property
    def full(self) -> bool:
        return len(self.in_flight) == self.options.queue_depth

    def push(self, inputs: list, name: str, item: Any) -> None:
        """Queue one image's inputs. name identifies the image in errors, and pull returns item with its result."""
        if self._runner is None:
            self._runner = self.component.build(inputs, run_options=self.options)

        if not self._runner.push(inputs):
            raise RuntimeError(f"the detector rejected {name}")
        self.in_flight.append((name, item, inputs))

    def pull(self) -> tuple[str, Any, Any]:
        """Return the oldest image's name, item and result."""
        # Keep the input tensors until their result arrives. The runner may still read them.
        sample = self._runner.pull(self.timeout_ms)
        name, item, _ = self.in_flight.popleft()
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no detector output within {self.timeout_ms} ms for {name}")

        return name, item, sample

    def close_input(self) -> None:
        if self._runner is not None:
            self._runner.close_input()


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        try:
            for item in items[PREFETCH:]:
                yield pending.popleft().result()
                pending.append(pool.submit(load, item))

            while pending:
                yield pending.popleft().result()
        finally:
            # On an early exit, skip the images not started yet. The pool still waits for those in progress.
            for future in pending:
                future.cancel()


def log_progress(count: int, total: int, started: float) -> None:
    if count == 1 or count % 250 == 0 or count == total:
        ms_per_image = (time.monotonic() - started) * 1000 / count
        log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")


def parse_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="component=<path>; text_encoder and detector")
    parser.add_argument("--dataset", required=True, help="coco-2017-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", type=Path, help="package root; prompt_assets default to the MPK location")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many images")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_id = dataset_id
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> dict[str, Path]:
    mpks = dict(value.split("=", 1) for value in values if "=" in value)
    if len(values) != len(COMPONENTS) or set(mpks) != set(COMPONENTS) or not all(mpks.values()):
        raise SystemExit("--mpk must name exactly text_encoder=<path> and detector=<path>")

    return {name: Path(path) for name, path in mpks.items()}


def prompt_runtime_dirs(mpks: dict[str, Path], resources: Path | None) -> dict[str, Path]:
    return {
        "prompt_assets": runtime_directory(
            mpks["text_encoder"],
            resources,
            component="text_encoder",
            folder="prompt_assets",
            marker="tokenizer.json",
        )
    }


def save_prompt_embeddings(path: Path, prompt_embeddings: Any, categories: np.ndarray) -> None:
    """Save the encoded BF16 prompts and COCO category IDs beside the accuracy report."""
    np.savez(
        path,
        text_embeddings=prompt_embeddings.vectors[None],
        prompt_mask=prompt_embeddings.mask[None],
        category_ids=categories,
    )


def coco_rows(boxes: np.ndarray, image_id: int, categories: np.ndarray) -> np.ndarray:
    """Map source corners and name indices to COCO [image_id, x, y, w, h, score, category_id]."""
    x1, y1, x2, y2, scores, labels = boxes.astype(np.float64).T
    ids = np.full(len(boxes), image_id)

    return np.column_stack((ids, x1, y1, x2 - x1, y2 - y1, scores, categories[labels.astype(int)]))


def coco_stats(scorer: Any, metrics: dict[str, str], max_detections: list[int]) -> dict[str, float]:
    """Return every declared metric by its COCOeval label; COCOeval reports -1 for an empty object-size range."""
    if list(scorer.params.maxDets) != max_detections:
        raise ValueError(f"expected COCOeval maxDets {max_detections}, got {scorer.params.maxDets}")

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
