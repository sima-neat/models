r"""Measure DINOv3 ConvNeXt Large k-NN top-1 accuracy on ImageNet with its MPK on a Modalix board.

Run from /media/nvme/neat-tests/dinov3_convnext_large on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/dinov3_convnext_large/scripts/accuracy.py \
        --mpk model=build/dinov3_convnext_large/w16a16/model/dinov3_convnext_large_w16a16_mpk.tar.gz \
        --dataset imagenet-2012-val=/media/nvme/datasets/imagenet-2012-val \
        --limit 5000 \
        --output results/accuracy

It writes results/accuracy/model-report.json. --limit 5000 is the dataset's samples in model.yaml, which CI passes.

The model returns embeddings, not classes. Each evaluated image takes the class its most similar other evaluated images
vote for: leave-one-out k-NN on the class embeddings, with the 20 neighbours and the 0.07 temperature of DINO's k-NN
evaluation (eval_knn.py in facebookresearch/dino). Because an image's neighbours are the other evaluated images, --limit
draws a seeded sample of whole classes and scores all their validation images. At --limit 5000, that is all 50
validation images of 100 classes, which keeps a DevKit run short. Published k-NN scores cover all 1,000 classes and take
their neighbours from the ImageNet train set, so this score is not comparable with them.

Each image is decoded to RGB with Pillow. Neat resizes it straight to 224x224 with an antialiased bilinear filter and
normalizes it, and the script scores the embedding infer() returns. Neat's filter keeps fractions where Pillow rounds to
whole pixel values. Images over 4096 pixels are first halved, because Neat takes no larger source.
baseline_accuracy.py scores the FP32 ONNX with this script's evaluate().
"""

# Copied from models/dinov3_vit_s_16/scripts/accuracy.py

from __future__ import annotations

import argparse
import contextlib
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
from model_inputs.package import model_package
from model_report import log
from PIL import Image

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import Dinov3ConvnextLarge
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

VALIDATION_SPLIT = "val2012"
CLASSES = 1000
NEIGHBOURS = 20
TEMPERATURE = 0.07
# Images scored at once on one thread.
BLOCK = 250
# The board's numpy has no optimized BLAS: one large matrix product there runs about four times slower than
# einsum on tiles of this many images, which fit the CPU cache.
TILE = 500
# Images decode on worker threads while Neat processes the queued ones.
WORKERS = 4
PREFETCH = 8
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4
PULL_TIMEOUT_MS = 120_000
# One preprocessed HWC image in, its class embedding out (used by baseline_accuracy.py).
Embed = Callable[[np.ndarray], np.ndarray]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="imagenet-2012-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score every image of a seeded sample of classes, this many images")
    # The accuracy runner passes the package's resources, here only the license. The measurement reads none of them.
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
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


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight."""
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()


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


def load_dataset(dataset: Path, limit: int | None) -> tuple[dict[str, int], list[str]]:
    labels = validation_labels(dataset)
    names = evaluated_names(labels, limit)

    return labels, names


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


def predict(model: Dinov3ConvnextLarge, dataset: Path, names: Sequence[str]) -> tuple[np.ndarray, float]:
    """Queue images on the model's configured runner, collect class embeddings in dataset order and time the loop.

    The runner returns results in push order, so each result belongs to the oldest image in flight.
    The timed loop includes image loading, runner startup, inference and reading the embeddings.
    """

    def load_tensor(name: str) -> Any:
        with Image.open(dataset / name) as source:
            image = np.asarray(source.convert("RGB"))

        return model.frame_tensor(image)

    def collect() -> None:
        name, _ = in_flight[0]
        sample = runner.pull(PULL_TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no result for {name} within {PULL_TIMEOUT_MS} ms")

        # The runner has finished reading the image's tensor once its result arrives.
        in_flight.popleft()
        embeddings.append(model.embeddings(sample.tensors).class_embedding)

        count = len(embeddings)
        if count == 1 or count % 500 == 0 or count == total:
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    embeddings = []
    in_flight = deque()
    total = len(names)
    runner = None

    started = time.monotonic()
    try:
        with contextlib.closing(prefetched(load_tensor, names)) as tensors:
            for name, tensor in zip(names, tensors, strict=True):
                if runner is None:
                    runner = model.model.build([tensor], run_options=options)

                if len(in_flight) == QUEUE_DEPTH:
                    collect()

                if not runner.push([tensor]):
                    raise RuntimeError(f"the runner rejected {name}")
                in_flight.append((name, tensor))

        if runner is not None:
            runner.close_input()
            while in_flight:
                collect()

        elapsed = time.monotonic() - started
    finally:
        if runner is not None:
            runner.close()

    if not embeddings:
        raise ValueError("no images evaluated")

    return np.stack(embeddings), elapsed


def score_embeddings(
    embeddings: np.ndarray, labels: dict[str, int], names: Sequence[str], inference_seconds: float
) -> dict[str, Any]:
    """Score collected class embeddings with leave-one-out k-NN and format the dataset report entry."""
    started = time.monotonic()
    accuracy = knn_top1(embeddings, np.asarray([labels[name] for name in names]))
    scoring_seconds = time.monotonic() - started

    return {
        "metrics": {"knn_top1_accuracy": accuracy},
        "split": VALIDATION_SPLIT,
        "evaluated_samples": len(names),
        "available_samples": len(labels),
        "details": {
            "protocol": "leave-one-out k-NN on the class embeddings of the evaluated images",
            "neighbours": NEIGHBOURS,
            "temperature": TEMPERATURE,
            "evaluated_classes": len({labels[name] for name in names}),
            "inference_seconds": round(inference_seconds, 1),
            "scoring_seconds": round(scoring_seconds, 1),
        },
    }


def evaluate(dataset: Path, embed: Embed, limit: int | None = None) -> dict[str, Any]:
    """Score an FP32 host callable on ImageNet val or its --limit sample of classes."""

    def load_image(name: str) -> np.ndarray:
        return preprocess_image((dataset / name).read_bytes())

    labels, names = load_dataset(dataset, limit)
    embeddings: np.ndarray | None = None
    total = len(names)

    started = time.monotonic()
    images = prefetched(load_image, names)

    for count, (name, image) in enumerate(zip(names, images, strict=True), start=1):
        embedding = embed(image)
        if not np.isfinite(embedding).all() or not embedding.any():
            raise ValueError(f"unexpected class embedding for {name}")

        if embeddings is None:
            embeddings = np.empty((total, embedding.size), dtype=np.float32)

        embeddings[count - 1] = embedding

        if count == 1 or count % 500 == 0 or count == total:
            ms_per_image = (time.monotonic() - started) * 1000 / count
            log(f"{count}/{total} images, {ms_per_image:.0f} ms/image")

    inference_seconds = time.monotonic() - started
    if embeddings is None:
        raise ValueError("no images evaluated")

    return score_embeddings(embeddings, labels, names, inference_seconds)


def save_report(args: argparse.Namespace, result: dict[str, Any]) -> None:
    report = model_report.from_accuracy({args.dataset_id: result})
    report.save(args.output)

    rounded = {name: round(value, 4) for name, value in result["metrics"].items()}
    print(json.dumps(rounded))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpk = parse_mpks(args.mpk)

    labels, names = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("dinov3_convnext_large", {"model": mpk}) as model_package_dir,
        # ImageNet images are up to 5005 pixels long, so size the buffers for the largest source Neat takes.
        Dinov3ConvnextLarge(
            model_package_dir,
            max_frame_width=Dinov3ConvnextLarge.MAX_SOURCE_SIDE,
            max_frame_height=Dinov3ConvnextLarge.MAX_SOURCE_SIDE,
        ) as model,
    ):
        embeddings, inference_seconds = predict(model, args.dataset_dir, names)

    result = score_embeddings(embeddings, labels, names, inference_seconds)
    save_report(args, result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
