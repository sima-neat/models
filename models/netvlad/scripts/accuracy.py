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

import contextlib
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from PIL import Image
from utils.accuracy_helpers import (
    Listing,
    RunnerQueue,
    max_image_size,
    parse_args,
    parse_mpks,
    prefetched,
    read_listing,
    save_report,
)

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
    """Queue images on the model's configured runner and store their descriptors in dataset order."""

    def load_image(name: str) -> np.ndarray:
        with Image.open(dataset / IMAGES / name) as source:
            return np.array(source.convert("RGB"), dtype=np.uint8)

    def collect() -> None:
        """Store the oldest image's descriptor."""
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
    args = parse_args(__doc__, argv)
    mpk = parse_mpks(args.mpk)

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

    save_report(
        args,
        recalls,
        split=SPLIT,
        published=PUBLISHED,
        evaluated=len(predictions),
        available=len(listing.queries),
        database_images=len(listing.database),
        inference_seconds=elapsed,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
