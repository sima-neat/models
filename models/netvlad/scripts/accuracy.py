"""Measure NetVLAD Pittsburgh 30k test Recall@1/5/10 with its MPK on a Modalix DevKit.

See docs/getting-started.md for setup and commands. Protocol (after Patch-NetVLAD): Pittsburgh 30k test
database and queries in pitts30k_test.mat order (`subset.sample` draws queries under `--limit`, matched against
the whole database), Pillow RGB decode, Neat 640x480 stretch and ImageNet normalization, 4,096-value descriptors,
and L2 Recall@1/5/10/20/50/100 at 25 m tolerance (publishing 1, 5, and 10).
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from model_report.accuracy import RunnerQueue, parse_accuracy_args, parse_mpk, prefetched, save_accuracy_report
from PIL import Image
from utils.accuracy_helpers import Listing, max_image_size, read_listing

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import Netvlad
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

# pitts30k-val holds the official test split. pitts30k_test.tsv lists role, image path, UTM easting and northing
# in pitts30k_test.mat order.
LISTING = "pitts30k_test.tsv"
IMAGES = "images"
SPLIT = "test"
DESCRIPTOR_SIZE = 4096
# pitts30k_test.mat posDistThr: a retrieved database image within 25 m of the query is correct.
POSITIVE_METERS = 25.0
# Patch-NetVLAD's performance.ini n_values_all. The papers publish N = 1, 5 and 10.
RECALL_AT = (1, 5, 10, 20, 50, 100)
PUBLISHED = (1, 5, 10)
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4


def load_dataset(dataset: Path, limit: int | None) -> tuple[Listing, list[int]]:
    listing = read_listing(dataset, LISTING)
    measured = subset.sample(range(len(listing.queries)), limit)

    return listing, measured


def positives(database: np.ndarray, queries: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(np.linalg.norm(database - query, axis=1) <= POSITIVE_METERS) for query in queries]


def nearest(database: np.ndarray, queries: np.ndarray, count: int) -> np.ndarray:
    # The query's own squared norm is constant across database images, so omit it when ranking.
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
    hits = [np.isin(ranked, matches) for ranked, matches in zip(predictions, truth, strict=True)]

    return {n: float(np.mean([found[:n].any() for found in hits])) for n in RECALL_AT}


def describe(model: Netvlad, dataset: Path, names: Sequence[str], label: str) -> np.ndarray:
    def load_image(name: str) -> np.ndarray:
        with Image.open(dataset / IMAGES / name) as source:
            return np.array(source.convert("RGB"), dtype=np.uint8)

    def collect() -> None:
        (index, _), sample = queue.pull()
        descriptors[index] = model.descriptor(sample.tensors)

        count = index + 1
        if count == 1 or count % 1000 == 0 or count == len(names):
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{label}: {count}/{len(names)}, {ms_per_image:.0f} ms/image")

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    descriptors = np.empty((len(names), DESCRIPTOR_SIZE), dtype=np.float32)
    started = time.monotonic()

    with (
        RunnerQueue(model.model, options) as queue,
        contextlib.closing(prefetched(load_image, names)) as images,
    ):
        for index, image in enumerate(images):
            tensor = model.frame_tensor(image)
            if queue.full:
                collect()
            queue.push(tensor, (index, names[index]))

        queue.close_input()
        while queue.in_flight:
            collect()

    return descriptors


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpk = parse_mpk(args.mpk)

    listing, measured = load_dataset(args.dataset_dir, args.limit)
    queries = [listing.queries[index] for index in measured]
    minimum = Netvlad.FRAME_WIDTH, Netvlad.FRAME_HEIGHT
    names = [*listing.database, *queries]
    max_width, max_height = max_image_size(args.dataset_dir, IMAGES, names, minimum)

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

    save_accuracy_report(
        args.output,
        args.dataset_id,
        {f"recall_at_{n}": recalls[n] for n in PUBLISHED},
        split=SPLIT,
        evaluated_samples=len(predictions),
        available_samples=len(listing.queries),
        details={
            "database_images": len(listing.database),
            "recall_at": {str(n): round(value, 4) for n, value in recalls.items()},
            "inference_seconds": round(elapsed, 1),
        },
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
