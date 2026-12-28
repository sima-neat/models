"""Generic accuracy-stage CLI, MPK-argument, prefetch, runner-queue, progress, and report helpers.

Hashed import-scoped into accuracy fingerprints (ACCURACY_HELPER_TOOLING in
tools/model_registry/fingerprints.py) so an edit here never invalidates performance, compile, or
conversion stages. Imports only the Python standard library and model_report, so host baseline
scripts can import accuracy.py without PyNeat, OpenCV, or NumPy.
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

# Decode inputs on worker threads while Neat processes the queued frames.
WORKERS = 4
PREFETCH = 8
PULL_TIMEOUT_MS = 120_000


def parse_accuracy_args(description: str, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse standard accuracy.py arguments (--mpk <component>=<path>, --dataset, --output, --limit)."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="<component>=<compiled archive>")
    parser.add_argument("--dataset", required=True, help="<dataset-id>=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many items")
    parser.add_argument("--resources", type=Path, help="directory holding package runtime files or licenses")
    args = parser.parse_args(argv)
    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")
    dataset_id, dataset_dir = args.dataset.split("=", 1)
    if not dataset_id or not dataset_dir:
        parser.error("--dataset must be <id>=<extracted directory>")
    args.dataset_id = dataset_id
    args.dataset_dir = Path(dataset_dir)
    return args


def parse_mpk(values: Sequence[str], component: str = "model") -> Path:
    """Validate and return the single <component>=<path> entry passed to --mpk."""
    prefix = f"{component}="
    if len(values) != 1 or not values[0].startswith(prefix) or values[0] == prefix:
        raise SystemExit(f"--mpk must name exactly {component}=<path>")
    return Path(values[0].removeprefix(prefix))


def parse_mpks(values: Sequence[str], components: Sequence[str]) -> dict[str, Path]:
    """Validate and map <component>=<path> entries passed to --mpk for every declared component."""
    expected = tuple(components)
    parsed: dict[str, Path] = {}
    for entry in values:
        if "=" not in entry:
            raise SystemExit(f"--mpk must be <component>=<path>, got {entry!r}")
        name, path = entry.split("=", 1)
        if not name or not path:
            raise SystemExit(f"--mpk must be <component>=<path>, got {entry!r}")
        if name in parsed:
            raise SystemExit(f"duplicate --mpk entry for {name!r}")
        parsed[name] = Path(path)
    if set(parsed) != set(expected):
        raise SystemExit(f"--mpk must name exactly {', '.join(f'{c}=<path>' for c in expected)}")
    return {name: parsed[name] for name in expected}


class RunnerQueue:
    """FIFO push/pull queue pairing each runner output with the oldest item in flight.

    The first push builds the runner on the configured model, and leaving the context closes it.
    """

    def __init__(self, model: Any, options: Any, *, timeout_ms: int = PULL_TIMEOUT_MS) -> None:
        self.model = model
        self.options = options
        self.timeout_ms = timeout_ms
        self.in_flight: deque[tuple[Any, list[Any]]] = deque()
        self._runner: Any | None = None

    def __enter__(self) -> RunnerQueue:
        return self

    def __exit__(self, *_: object) -> None:
        if self._runner is not None:
            self._runner.close()

    @property
    def full(self) -> bool:
        return len(self.in_flight) == self.options.queue_depth

    def push(self, inputs: Any, item: Any) -> None:
        tensors = inputs if isinstance(inputs, list) else [inputs]
        if self._runner is None:
            self._runner = self.model.build(tensors, run_options=self.options)
        if not self._runner.push(tensors):
            raise RuntimeError(f"the runner rejected {item!r}")
        self.in_flight.append((item, tensors))

    def pull(self) -> tuple[Any, Any]:
        # Keep the pushed tensors alive until the result arrives because the runner may still read them.
        sample = self._runner.pull(self.timeout_ms)
        item, _ = self.in_flight.popleft()
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for {item!r} within {self.timeout_ms} ms")
        return item, sample

    def close_input(self) -> None:
        if self._runner is not None:
            self._runner.close_input()


def prefetched(
    load: Callable[[Any], Any],
    items: Sequence[Any],
    *,
    workers: int = WORKERS,
    prefetch: int = PREFETCH,
) -> Iterator[Any]:
    """Yield load(item) in order, keeping at most prefetch items in flight and cancelling queued work on exit."""
    pool = ThreadPoolExecutor(workers)
    try:
        pending = deque(pool.submit(load, item) for item in items[:prefetch])
        for item in items[prefetch:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))
        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def log_progress(count: int, total: int, started: float, *, every: int = 250, unit: str = "images") -> None:
    if count == 1 or count % every == 0 or count == total:
        ms_per_item = (time.monotonic() - started) * 1000 / count
        singular = unit[:-1] if unit.endswith("s") else unit
        model_report.log(f"{count}/{total} {unit}, {ms_per_item:.0f} ms/{singular}")


def save_accuracy_report(
    output: Path,
    dataset_id: str,
    metrics: dict[str, float],
    *,
    split: str,
    evaluated_samples: int,
    available_samples: int,
    details: dict[str, Any] | None = None,
) -> Any:
    """Build and save an accuracy model-report.json into output, print rounded metrics, and return the report."""
    entry: dict[str, Any] = {
        "metrics": metrics,
        "split": split,
        "evaluated_samples": evaluated_samples,
        "available_samples": available_samples,
    }
    if details is not None:
        entry["details"] = details
    report = model_report.from_accuracy({dataset_id: entry})
    report.save(output)
    measured = report.document["datasets"][dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))
    return report
