"""Measure DINOv3 ConvNeXt Large k-NN top-1 accuracy on ImageNet with its MPK on a Modalix board.

The model returns embeddings, not classes. Each evaluated image takes the class its most similar other evaluated
images vote for: leave-one-out k-NN on the class embeddings, with the 20 neighbours and the 0.07 temperature of
DINO's k-NN evaluation (eval_knn.py in facebookresearch/dino). Because an image's neighbours are the other evaluated
images, --limit draws a seeded sample of whole classes and scores all their validation images. model.yaml's
accuracy.samples sets it to 5,000 images, all 50 of 100 classes, which keeps a DevKit run short. Published k-NN
scores cover all 1,000 classes and take their neighbours from the ImageNet train set, so this score is not
comparable with them.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import model_report
import numpy as np
from calibration import preprocess_image
from model_inputs import subset
from model_report import log

VALIDATION_SPLIT = "val2012"
CLASSES = 1000
NEIGHBOURS = 20
TEMPERATURE = 0.07
# Images scored at once on one thread.
BLOCK = 250
# The board's numpy has no optimized BLAS: one large matrix product there runs about four times slower than
# einsum on tiles of this many images, which fit the CPU cache.
TILE = 500
# Images decode on worker threads while the MPK runs; Pillow releases the GIL while it decodes and resizes.
WORKERS = 4
PREFETCH = 8
# One preprocessed HWC image in, its class embedding out.
Embed = Callable[[np.ndarray], np.ndarray]


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])
        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))
        while pending:
            yield pending.popleft().result()


def parse_mpks(values: list[str]) -> Path:
    mpks = dict(value.split("=", 1) for value in values)
    if set(mpks) != {"model"}:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks["model"])


def validation_labels(dataset: Path) -> dict[str, int]:
    """Each validation image's class index, from the extracted dataset's labels file."""
    labels = json.loads((dataset / "annotations" / f"labels_{VALIDATION_SPLIT}.json").read_text(encoding="utf-8"))
    if len(labels["categories"]) != CLASSES:
        raise ValueError(f"expected {CLASSES} validation classes, found {len(labels['categories'])}")
    names = {image["id"]: f"{VALIDATION_SPLIT}/{image['file_name']}" for image in labels["images"]}
    return {names[annotation["image_id"]]: annotation["category_id"] for annotation in labels["annotations"]}


def evaluated_names(labels: dict[str, int], limit: int | None) -> list[str]:
    """The sorted image names to score: all of them, or with a limit every image of a seeded sample of classes."""
    available = sorted(labels)
    if limit is None:
        return available
    by_class = defaultdict(list)
    for name in available:
        by_class[labels[name]].append(name)
    sizes = sorted({len(names) for names in by_class.values()})
    if len(sizes) != 1:
        raise ValueError(f"expected the same number of images in every class, found class sizes {sizes}")
    (per_class,) = sizes
    if limit % per_class:
        raise ValueError(f"--limit {limit} is not a whole number of classes of {per_class} images")
    classes = set(subset.sample(sorted(by_class), limit // per_class))
    return [name for name in available if labels[name] in classes]


def similarities(queries: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """The cosine similarity of each query with every image, computed one TILE of images at a time."""
    result = np.empty((len(queries), len(unit)), dtype=np.float32)
    for start in range(0, len(unit), TILE):
        result[:, start : start + TILE] = np.einsum("ij,kj->ik", queries, unit[start : start + TILE])
    return result


def correct_in_block(unit: np.ndarray, classes: np.ndarray, start: int) -> int:
    """How many of the BLOCK images from start take their own class from their neighbours' vote."""
    similarity = similarities(unit[start : start + BLOCK], unit)
    rows = np.arange(len(similarity))
    # An image is never its own neighbour.
    similarity[rows, start + rows] = -np.inf
    nearest = np.argpartition(similarity, -NEIGHBOURS, axis=1)[:, -NEIGHBOURS:]
    weights = np.exp(np.take_along_axis(similarity, nearest, axis=1) / TEMPERATURE)
    votes = np.zeros((len(similarity), CLASSES), dtype=np.float64)
    np.add.at(votes, (rows[:, None], classes[nearest]), weights)
    return int(np.count_nonzero(votes.argmax(axis=1) == classes[start : start + BLOCK]))


def knn_top1(embeddings: np.ndarray, classes: np.ndarray) -> float:
    """The share of images whose class wins the vote of their NEIGHBOURS most similar other images.

    Similarity is the cosine of two embeddings, and a neighbour's vote weighs exp(similarity / TEMPERATURE).
    """
    if len(embeddings) <= NEIGHBOURS:
        raise ValueError(f"k-NN needs more than {NEIGHBOURS} images, got {len(embeddings)}")
    unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    # numpy releases the GIL inside einsum and argpartition, so blocks score on every core.
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        correct = pool.map(lambda start: correct_in_block(unit, classes, start), range(0, len(unit), BLOCK))
        return sum(correct) / len(unit)


def mpk_embedding(mpk: Path) -> Embed:
    """Run the MPK on the board and return each image's class embedding."""
    # Imported here: a host that scores the FP32 baseline has no PyNeat.
    import pyneat

    model = pyneat.Model(str(mpk))
    runner = None

    def embed(image: np.ndarray) -> np.ndarray:
        nonlocal runner
        tensor = pyneat.Tensor.from_numpy(image, copy=False)
        if runner is None:
            runner = model.build([tensor])
        outputs = [output.to_numpy(copy=False) for output in runner.run([tensor], timeout_ms=120000)]
        if len(outputs) != 2:
            raise ValueError(f"expected the class and patch embeddings, got {len(outputs)} outputs")
        # One vector for the image and one per patch: the class embedding is the smaller output.
        return min(outputs, key=lambda output: output.size).reshape(-1)

    return embed


def evaluate(dataset: Path, embed: Embed, limit: int | None = None) -> dict[str, Any]:
    """Score embed on ImageNet val or its --limit sample of classes, as model_report expects a dataset's result."""
    labels = validation_labels(dataset)
    names = evaluated_names(labels, limit)

    embeddings = None
    started = time.monotonic()
    images = prefetched(lambda name: preprocess_image((dataset / name).read_bytes()), names)
    for count, (name, image) in enumerate(zip(names, images), start=1):
        embedding = embed(image)
        if not np.isfinite(embedding).all() or not embedding.any():
            raise ValueError(f"unexpected class embedding for {name}")
        if embeddings is None:
            embeddings = np.empty((len(names), embedding.size), dtype=np.float32)
        embeddings[count - 1] = embedding
        if count == 1 or count % 500 == 0 or count == len(names):
            log(f"{count}/{len(names)} images, {(time.monotonic() - started) / count * 1000:.0f} ms/image")
    inference_seconds = time.monotonic() - started

    accuracy = knn_top1(embeddings, np.asarray([labels[name] for name in names]))
    return {
        "metrics": {"knn_top1_accuracy": accuracy},
        "split": VALIDATION_SPLIT, "evaluated_samples": len(names), "available_samples": len(labels),
        "details": {
            "protocol": "leave-one-out k-NN on the class embeddings of the evaluated images",
            "neighbours": NEIGHBOURS, "temperature": TEMPERATURE,
            "evaluated_classes": len({labels[name] for name in names}),
            "inference_seconds": round(inference_seconds, 1),
            "scoring_seconds": round(time.monotonic() - started - inference_seconds, 1),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score every image of a seeded sample of classes, this many images")
    # The accuracy runner passes the package's resources, here only the license. The measurement reads none of them.
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)
    dataset_id, dataset_dir = args.dataset.split("=", 1)

    result = evaluate(Path(dataset_dir), mpk_embedding(parse_mpks(args.mpk)), args.limit)
    report = model_report.from_accuracy({dataset_id: result})
    report.save(args.output)
    print(json.dumps({name: round(value, 4) for name, value in result["metrics"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
