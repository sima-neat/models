"""Measure PatchCore Wide ResNet-50-2 image AUROC on MVTec AD with its MPK on a Modalix DevKit.

See docs/getting-started.md for setup and commands. Protocol: PatchCore (Roth et al., CVPR 2022, arXiv 2106.08265v2)
per category over a seeded sample of whole MVTec AD categories. The patch features of every train/good image form a
memory bank, reduced to CORESET_RATIO of its patches by greedy farthest-point selection on a seeded random projection,
as the paper's PatchCore-1% does. A test image scores the distance of its patch farthest from the bank, reweighted by
the paper's Eq. 7 with the NEIGHBOURS nearest bank patches of that patch's match, as the patchcore-anomaly-detector
example in sima-neat/apps scores a frame. The score is the mean of the categories' image AUROCs. Neat stretches each
image to 224x224 without the paper's 256 resize and 224 center crop, so the score is not the paper's.
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from model_inputs import subset
from model_inputs.frame import read_rgb
from model_inputs.package import model_package
from model_report import log
from model_report.accuracy import (
    RunnerQueue,
    log_progress,
    parse_accuracy_args,
    parse_mpk,
    prefetched,
    save_accuracy_report,
)
from utils.accuracy_helpers import auroc, categories, category_images, coreset, squared_distances

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import PatchcoreWideResnet_50_2
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

FEATURES = 1536
PATCHES = 28 * 28
# The paper's PatchCore-1%, which scores 99.0 image AUROC in its Table 1, as do 10% and 25%.
CORESET_RATIO = 0.01
# The coreset's first pick and the projection, as the Apps example seeds its bank.
SEED = 0
# The bank neighbourhood of Eq. 7, the Apps example's NUM_NEIGHBORS and anomalib's num_neighbors.
NEIGHBOURS = 9
# Overlap transfers with execution while retaining at most four submitted inputs.
QUEUE_DEPTH = 4
# Each image's patch features, PATCHES rows of FEATURES, stacked in the order of the given paths.
Extract = Callable[[Sequence[Path]], np.ndarray]


def load_dataset(dataset: Path, limit: int | None) -> tuple[list[str], int]:
    """The seeded sample of whole categories, and how many the archive holds."""
    available = categories(dataset)
    return subset.sample(available, limit), len(available)


def predict(model: PatchcoreWideResnet_50_2, paths: Sequence[Path]) -> np.ndarray:
    """Every image's float32 patch features from the class's graph, the rows infer() returns for each image."""

    def load_tensor(path: Path) -> Any:
        return model.frame_tensor(read_rgb(path))

    def collect() -> None:
        nonlocal count
        _, sample = queue.pull()
        features[count * PATCHES : (count + 1) * PATCHES] = model.patch_features(sample.tensors)
        count += 1
        log_progress(count, len(paths), started, every=100)

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    features = np.empty((len(paths) * PATCHES, FEATURES), dtype=np.float32)
    count = 0
    started = time.monotonic()
    with RunnerQueue(model.model, options) as queue:
        with contextlib.closing(prefetched(load_tensor, paths)) as tensors:
            for path, tensor in zip(paths, tensors, strict=True):
                if queue.full:
                    collect()
                queue.push(tensor, path)

        queue.close_input()
        while queue.in_flight:
            collect()

    if count != len(paths):
        raise RuntimeError(f"expected patch features of {len(paths)} images, got {count}")

    return features


def evaluate(dataset: Path, extract: Extract, limit: int | None = None) -> dict[str, Any]:
    """Score extract on MVTec AD or its --limit sample of categories, as save_accuracy_report expects."""
    evaluated, available = load_dataset(dataset, limit)
    started = time.monotonic()
    inference_seconds = 0.0
    per_category = {}

    def timed(paths: Sequence[Path]) -> np.ndarray:
        nonlocal inference_seconds
        extracting = time.monotonic()
        features = extract(paths)
        inference_seconds += time.monotonic() - extracting
        return features

    for category in evaluated:
        per_category[category] = score_category(dataset, category, timed)
        log(f"{category}: image AUROC {per_category[category]['auroc']:.4f}, {time.monotonic() - started:.0f} s")

    return {
        "metrics": {"image_auroc": float(np.mean([result["auroc"] for result in per_category.values()]))},
        "split": "test",
        "evaluated_samples": len(evaluated),
        "available_samples": available,
        "details": {
            "protocol": "PatchCore per category: train/good memory bank, Eq. 7 image score, mean of category AUROCs",
            "coreset_ratio": CORESET_RATIO,
            "neighbours": NEIGHBOURS,
            "categories": {
                category: {**result, "auroc": round(result["auroc"], 4)} for category, result in per_category.items()
            },
            "inference_seconds": round(inference_seconds, 1),
            # Building the banks and scoring the test images.
            "scoring_seconds": round(time.monotonic() - started - inference_seconds, 1),
        },
    }


def score_category(dataset: Path, category: str, extract: Extract) -> dict[str, Any]:
    """Build the category's bank from its train images and score its test images."""
    train, test, labels = category_images(dataset, category)
    features = extract(train)
    bank = features[coreset(features, CORESET_RATIO, SEED)]
    del features
    bank_norms = np.einsum("ij,ij->i", bank, bank)

    test_features = extract(test).reshape(len(test), PATCHES, FEATURES)
    # numpy releases the GIL inside einsum, so test images score on every core.
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        scores = pool.map(lambda patches: image_score(patches, bank, bank_norms), test_features)
        scores = np.fromiter(scores, dtype=np.float64, count=len(test))

    return {"auroc": auroc(scores, labels), "train_images": len(train), "test_images": len(test), "bank": len(bank)}


def image_score(patches: np.ndarray, bank: np.ndarray, bank_norms: np.ndarray) -> float:
    """The paper's Eq. 6 and 7: the largest nearest-bank distance of a patch, weighted by 1 minus the softmax share
    of its match among the distances from that patch to its match's NEIGHBOURS nearest bank patches."""
    distances = squared_distances(patches, bank, bank_norms)
    nearest = distances.min(axis=1)
    worst = int(np.argmax(nearest))
    match = int(np.argmin(distances[worst]))
    to_match = squared_distances(bank[match : match + 1], bank, bank_norms)[0]
    neighbourhood = np.argsort(to_match, kind="stable")[: min(NEIGHBOURS, len(bank))]
    support = np.sqrt(distances[worst, neighbourhood].astype(np.float64))
    weights = np.exp(support - support.max())
    return float((1 - weights[0] / weights.sum()) * np.sqrt(nearest[worst]))


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpk = parse_mpk(args.mpk)

    with (
        model_package("patchcore_wide_resnet_50_2", {"model": mpk}) as model_package_dir,
        # MVTec AD images are up to 1024 pixels on a side, within the largest source Neat takes.
        PatchcoreWideResnet_50_2(
            model_package_dir,
            max_frame_width=PatchcoreWideResnet_50_2.MAX_SOURCE_SIDE,
            max_frame_height=PatchcoreWideResnet_50_2.MAX_SOURCE_SIDE,
        ) as model,
    ):
        result = evaluate(args.dataset_dir, lambda paths: predict(model, paths), args.limit)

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
