r"""Measure NetVLAD Pittsburgh 30k test Recall@1/5/10 with its MPK on a Modalix board, as Patch-NetVLAD evaluates.

Run from /media/nvme/neat-tests/netvlad on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/netvlad/scripts/accuracy.py \
        --mpk model=build/netvlad/w8a8_mixed/model/netvlad_w8a8_mixed_mpk.tar.gz \
        --dataset pitts30k-val=/media/nvme/datasets/pitts30k-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

Evaluation protocol, after Patch-NetVLAD's evaluation (https://github.com/QVPR/Patch-NetVLAD):

- Split: the Pittsburgh 30k test database and queries in pitts30k_test.mat order. `subset.sample` draws queries
  when `--limit` is set, and every query is matched against the whole database.
- Transforms: decode to RGB with Pillow. Neat stretches each image to 640x480 and applies ImageNet normalization.
- Decoding: the MPK returns one unit-length 4,096-value descriptor per image.
- Metrics: Recall@N, the share of queries with a database image within 25 m among their N nearest descriptors
  in L2 distance, for N in Patch-NetVLAD's 1, 5, 10, 20, 50 and 100. The report publishes N = 1, 5 and 10.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, TypeVar

import model_report
import numpy as np
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from PIL import Image

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import Netvlad
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

# pitts30k-val holds the official test split; pitts30k_test.tsv lists role, image path, UTM easting and northing
# in pitts30k_test.mat order.
LISTING = "pitts30k_test.tsv"
IMAGES = "images"
SPLIT = "test"
DESCRIPTOR_SIZE = 4096
# pitts30k_test.mat posDistThr: a retrieved database image within 25 m of the query is correct.
POSITIVE_METERS = 25.0
# Patch-NetVLAD's performance.ini n_values_all; the papers publish N = 1, 5 and 10.
RECALL_AT = (1, 5, 10, 20, 50, 100)
PUBLISHED = (1, 5, 10)
# Images decode on worker threads while the MPK runs; Pillow releases the GIL while decoding.
WORKERS = 4
PREFETCH = 8
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4
PULL_TIMEOUT_MS = 120_000

Item = TypeVar("Item")
Loaded = TypeVar("Loaded")


class Listing(NamedTuple):
    """The test split's database and query image paths with their UTM positions, in the official order."""

    database: list[str]
    database_utm: np.ndarray
    queries: list[str]
    query_utm: np.ndarray


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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


def prefetched(load: Callable[[Item], Loaded], items: Sequence[Item]) -> Iterator[Loaded]:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


def read_listing(dataset: Path) -> Listing:
    rows = [line.split("\t") for line in (dataset / LISTING).read_text(encoding="utf-8").splitlines()]
    split = {role: [row for row in rows if row[0] == role] for role in ("database", "query")}
    if not split["database"] or not split["query"] or len(rows) != len(split["database"]) + len(split["query"]):
        raise ValueError(f"{LISTING} must list database and query rows only")

    positions = {role: np.asarray([row[2:4] for row in items], dtype=np.float64) for role, items in split.items()}

    return Listing(
        database=[row[1] for row in split["database"]],
        database_utm=positions["database"],
        queries=[row[1] for row in split["query"]],
        query_utm=positions["query"],
    )


def load_dataset(dataset: Path, limit: int | None) -> tuple[Listing, list[int]]:
    listing = read_listing(dataset)
    measured = subset.sample(range(len(listing.queries)), limit)

    return listing, measured


def max_image_size(dataset: Path, names: Sequence[str], minimum: tuple[int, int]) -> tuple[int, int]:
    """Return the width and height needed for all images, starting at the model's default capacity."""
    max_width, max_height = minimum
    for name in names:
        with Image.open(dataset / IMAGES / name) as source:
            width, height = source.size
        max_width = max(max_width, width)
        max_height = max(max_height, height)

    return max_width, max_height


def positives(database: np.ndarray, queries: np.ndarray) -> list[np.ndarray]:
    """Database indices within POSITIVE_METERS of each query, as scikit-learn's radius_neighbors returns them."""
    return [np.flatnonzero(np.linalg.norm(database - query, axis=1) <= POSITIVE_METERS) for query in queries]


def nearest(database: np.ndarray, queries: np.ndarray, count: int) -> np.ndarray:
    """The count database indices closest to each query in squared L2 distance, nearest first (faiss IndexFlatL2).

    The query's own squared norm is the same for every database image, so the ranking leaves it out.
    """
    norms = np.einsum("ij,ij->i", database, database)
    ranked = []
    for start in range(0, len(queries), 512):
        block = queries[start : start + 512]
        distances = norms[None, :] - 2.0 * block @ database.T
        top = np.argpartition(distances, count - 1, axis=1)[:, :count]
        order = np.argsort(np.take_along_axis(distances, top, axis=1), axis=1, kind="stable")
        ranked.append(np.take_along_axis(top, order, axis=1))

    return np.concatenate(ranked)


def recall_at(predictions: np.ndarray, truth: list[np.ndarray]) -> dict[int, float]:
    """Share of queries with a true match among their first N predictions, for each N in RECALL_AT."""
    hits = [np.isin(ranked, matches) for ranked, matches in zip(predictions, truth, strict=True)]

    return {n: float(np.mean([found[:n].any() for found in hits])) for n in RECALL_AT}


def describe(model: Netvlad, dataset: Path, names: Sequence[str], label: str) -> np.ndarray:
    """Queue images on the model's configured runner and store their descriptors in dataset order.

    The runner returns results in push order, so each descriptor belongs to the oldest image in flight.
    """

    def load_image(name: str) -> np.ndarray:
        with Image.open(dataset / IMAGES / name) as source:
            return np.array(source.convert("RGB"), dtype=np.uint8)

    def collect() -> None:
        index, _ = in_flight[0]
        sample = runner.pull(PULL_TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for {label} image {names[index]} within {PULL_TIMEOUT_MS} ms")

        # The runner has consumed the tensor once its result arrives.
        in_flight.popleft()
        descriptors[index] = model.descriptor(sample.tensors)

        count = index + 1
        if count == 1 or count % 1000 == 0 or count == total:
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{label}: {count}/{total}, {ms_per_image:.0f} ms/image")

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    descriptors = np.empty((len(names), DESCRIPTOR_SIZE), dtype=np.float32)
    in_flight = deque()
    total = len(names)
    runner = None

    started = time.monotonic()
    try:
        with contextlib.closing(prefetched(load_image, names)) as images:
            for index, image in enumerate(images):
                tensor = model.frame_tensor(image)
                if runner is None:
                    runner = model.model.build([tensor], run_options=options)

                if len(in_flight) == QUEUE_DEPTH:
                    collect()

                if not runner.push([tensor]):
                    raise RuntimeError(f"the runner rejected {label} image {names[index]}")
                in_flight.append((index, tensor))

        if runner is not None:
            runner.close_input()
            while in_flight:
                collect()
    finally:
        if runner is not None:
            runner.close()

    return descriptors


def save_report(
    args: argparse.Namespace,
    recalls: dict[int, float],
    evaluated: int,
    available: int,
    database_images: int,
    inference_seconds: float,
) -> None:
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": {f"recall_at_{n}": recalls[n] for n in PUBLISHED},
                "split": SPLIT,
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpk = parse_mpks(args.mpk)

    listing, measured = load_dataset(args.dataset_dir, args.limit)
    queries = [listing.queries[index] for index in measured]
    minimum = Netvlad.FRAME_WIDTH, Netvlad.FRAME_HEIGHT
    names = [*listing.database, *queries]
    max_width, max_height = max_image_size(args.dataset_dir, names, minimum)

    started = time.monotonic()
    with (
        model_package("netvlad", {"model": mpk}) as model_package_dir,
        Netvlad(model_package_dir, max_frame_width=max_width, max_frame_height=max_height) as model,
    ):
        descriptors = describe(model, args.dataset_dir, names, "Pitts30k")

    database_descriptors = descriptors[: len(listing.database)]
    query_descriptors = descriptors[len(listing.database) :]

    predictions = nearest(database_descriptors, query_descriptors, max(RECALL_AT))
    recalls = recall_at(predictions, positives(listing.database_utm, listing.query_utm[measured]))
    elapsed = time.monotonic() - started

    save_report(args, recalls, len(predictions), len(listing.queries), len(listing.database), elapsed)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
