"""Measure DINOv3 ConvNeXt Small k-NN top-1 accuracy on ImageNet with its MPK on a Modalix DevKit.

See docs/getting-started.md for setup and commands. Protocol: leave-one-out k-NN on class embeddings
(20 neighbours, temperature 0.07, after DINO's eval_knn.py) over a seeded sample of whole ImageNet-2012 val2012
classes (50 images per class, not comparable with published 1,000-class train-set scores). Images decode to RGB
with Pillow, halve when larger than 4096 px, and Neat bilinearly stretches to 224x224 and normalizes them.
"""

# Copied from models/dinov3_vit_s_16/scripts/accuracy.py

from __future__ import annotations

import contextlib
import os
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from calibration import preprocess_image
from model_inputs import subset
from model_inputs.package import model_package
from model_report.accuracy import (
    RunnerQueue,
    log_progress,
    parse_accuracy_args,
    parse_mpk,
    prefetched,
    save_accuracy_report,
)
from PIL import Image
from utils.accuracy_helpers import similarities, validation_labels

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import Dinov3ConvnextSmall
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
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4
# One preprocessed HWC image in, its class embedding out (used by baseline_accuracy.py).
Embed = Callable[[np.ndarray], np.ndarray]


def load_dataset(dataset: Path, limit: int | None) -> tuple[dict[str, int], list[str]]:
    labels = validation_labels(dataset, VALIDATION_SPLIT, CLASSES)
    names = evaluated_names(labels, limit)

    return labels, names


def evaluated_names(labels: dict[str, int], limit: int | None) -> list[str]:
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


def predict(model: Dinov3ConvnextSmall, dataset: Path, names: Sequence[str]) -> tuple[np.ndarray, float]:
    def load_tensor(name: str) -> Any:
        with Image.open(dataset / name) as source:
            image = np.asarray(source.convert("RGB"))

        return model.frame_tensor(image)

    def collect() -> None:
        _, sample = queue.pull()
        embeddings.append(model.embeddings(sample.tensors).class_embedding)
        log_progress(len(embeddings), len(names), started, every=500)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    embeddings = []
    started = time.monotonic()
    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_tensor, names)) as tensors:
            for name, tensor in zip(names, tensors, strict=True):
                if queue.full:
                    collect()
                queue.push(tensor, name)

        queue.close_input()
        while queue.in_flight:
            collect()

        elapsed = time.monotonic() - started

    if not embeddings:
        raise ValueError("no images evaluated")

    return np.stack(embeddings), elapsed


def score_embeddings(
    embeddings: np.ndarray, labels: dict[str, int], names: Sequence[str], inference_seconds: float
) -> dict[str, Any]:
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


def knn_top1(embeddings: np.ndarray, classes: np.ndarray) -> float:
    if len(embeddings) <= NEIGHBOURS:
        raise ValueError(f"k-NN needs more than {NEIGHBOURS} images, got {len(embeddings)}")

    unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    # numpy releases the GIL inside einsum and argpartition, so blocks score on every core.
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        correct = pool.map(lambda start: correct_in_block(unit, classes, start), range(0, len(unit), BLOCK))
        return sum(correct) / len(unit)


def correct_in_block(unit: np.ndarray, classes: np.ndarray, start: int) -> int:
    similarity = similarities(unit[start : start + BLOCK], unit, TILE)
    rows = np.arange(len(similarity))
    # An image is never its own neighbour.
    similarity[rows, start + rows] = -np.inf

    nearest = np.argpartition(similarity, -NEIGHBOURS, axis=1)[:, -NEIGHBOURS:]
    weights = np.exp(np.take_along_axis(similarity, nearest, axis=1) / TEMPERATURE)
    votes = np.zeros((len(similarity), CLASSES), dtype=np.float64)
    np.add.at(votes, (rows[:, None], classes[nearest]), weights)

    return int(np.count_nonzero(votes.argmax(axis=1) == classes[start : start + BLOCK]))


def evaluate(dataset: Path, embed: Embed, limit: int | None = None) -> dict[str, Any]:
    def load_image(name: str) -> np.ndarray:
        return preprocess_image((dataset / name).read_bytes())

    labels, names = load_dataset(dataset, limit)
    embeddings: np.ndarray | None = None
    total = len(names)

    started = time.monotonic()
    with contextlib.closing(prefetched(load_image, names)) as images:
        for count, (name, image) in enumerate(zip(names, images, strict=True), start=1):
            embedding = embed(image)
            if not np.isfinite(embedding).all() or not embedding.any():
                raise ValueError(f"unexpected class embedding for {name}")

            if embeddings is None:
                embeddings = np.empty((total, embedding.size), dtype=np.float32)

            embeddings[count - 1] = embedding
            log_progress(count, total, started, every=500)

    inference_seconds = time.monotonic() - started
    if embeddings is None:
        raise ValueError("no images evaluated")

    return score_embeddings(embeddings, labels, names, inference_seconds)


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpk = parse_mpk(args.mpk)

    labels, names = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("dinov3_convnext_small", {"model": mpk}) as model_package_dir,
        # ImageNet images are up to 5005 pixels long, so size the buffers for the largest source Neat takes.
        Dinov3ConvnextSmall(
            model_package_dir,
            max_frame_width=Dinov3ConvnextSmall.MAX_SOURCE_SIDE,
            max_frame_height=Dinov3ConvnextSmall.MAX_SOURCE_SIDE,
        ) as model,
    ):
        embeddings, inference_seconds = predict(model, args.dataset_dir, names)

    result = score_embeddings(embeddings, labels, names, inference_seconds)
    save_accuracy_report(
        args.output,
        args.dataset_id,
        result["metrics"],
        split=result["split"],
        evaluated_samples=result["evaluated_samples"],
        available_samples=result["available_samples"],
        details=result["details"],
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
