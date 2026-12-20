"""Measure PatchCore Wide ResNet-50-2 image AUROC on MVTec AD with its MPK on a Modalix board.

The model returns patch features, not scores; PatchCore (Roth et al., CVPR 2022, arXiv 2106.08265v2) scores them.
For each category, the patch features of every defect-free train image form a memory bank, reduced to CORESET_RATIO
of its patches by greedy farthest-point selection on a seeded random projection, as the paper's PatchCore-1% does.
A test image's score is the distance of its patch farthest from the bank, reweighted by the paper's Eq. 7 with the
NEIGHBOURS nearest bank patches of that patch's match, as the patchcore-anomaly-detector example in sima-neat/apps
scores a frame. Each category's AUROC ranks its defective test images against its good ones, and the reported score
is the mean over the evaluated categories, as the paper's Table 1 reports it. --limit draws whole categories.

Images are stretched to 224x224 as the Apps example does, not resized to 256 and center-cropped to 224 as the paper
does, so this score is not the paper's.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import model_report
import numpy as np
from calibration import preprocess_image
from model_inputs import subset
from model_report import log

FEATURES = 1536
PATCHES = 28 * 28
# The paper's PatchCore-1%, which scores 99.0 image AUROC in its Table 1, as do 10% and 25%.
CORESET_RATIO = 0.01
# The coreset is chosen on a random projection of the features to this many dimensions, which keeps the greedy
# selection affordable on the board's CPU; the paper and anomalib project the same way before the selection.
PROJECTION = 128
# The coreset's first pick and the projection, as the Apps example seeds its bank.
SEED = 0
# The bank neighbourhood of Eq. 7, the Apps example's NUM_NEIGHBORS and anomalib's num_neighbors.
NEIGHBOURS = 9
# Bank patches compared at once, so a tile of the bank and the 784 query patches fit the CPU cache. The board's numpy
# has no optimized BLAS; models/dinov3_convnext_tiny measured one large product there four times slower than einsum on
# tiles.
TILE = 512
# Images decode on worker threads while the MPK runs; OpenCV releases the GIL while it decodes and resizes.
WORKERS = 4
PREFETCH = 8
# One preprocessed HWC image in, its 784 patch features out.
Extract = Callable[[np.ndarray], np.ndarray]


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


def categories(dataset: Path) -> list[str]:
    """The categories of the extracted archive, each a top-level folder with train/good and test."""
    found = sorted(
        path.name for path in dataset.iterdir() if (path / "train" / "good").is_dir() and (path / "test").is_dir()
    )
    if not found:
        raise ValueError(f"{dataset} holds no category with train/good/ and test/")
    return found


def category_images(dataset: Path, category: str) -> tuple[list[Path], list[Path], np.ndarray]:
    """The category's train images, its test images, and each test image's label, 1 for a defect and 0 for good."""
    train = sorted((dataset / category / "train" / "good").glob("*.png"))
    test = sorted((dataset / category / "test").glob("*/*.png"))
    labels = np.asarray([int(path.parent.name != "good") for path in test])
    if not train or labels.min(initial=1) != 0 or labels.max(initial=0) != 1:
        raise ValueError(f"{category} needs train images and both good and defective test images")
    return train, test, labels


def decode(output: np.ndarray) -> np.ndarray:
    """The patch features as PATCHES rows of FEATURES, from a channels-last or channels-first output."""
    features = np.squeeze(output)
    if features.shape == (FEATURES, 28, 28):
        features = features.transpose(1, 2, 0)
    if features.shape != (28, 28, FEATURES):
        raise ValueError(f"expected 28x28 patches of {FEATURES} features, got shape {output.shape}")
    if not np.isfinite(features).all():
        raise ValueError("non-finite patch features")
    return features.reshape(PATCHES, FEATURES)


def extract_all(extract: Extract, paths: list[Path]) -> np.ndarray:
    """Every image's patch features stacked, float16 to halve the memory of a large category."""
    features = np.empty((len(paths) * PATCHES, FEATURES), dtype=np.float16)
    images = prefetched(lambda path: preprocess_image(path.read_bytes()), paths)
    for index, image in enumerate(images):
        features[index * PATCHES : (index + 1) * PATCHES] = extract(image)
    return features


def coreset(features: np.ndarray, ratio: float, seed: int) -> np.ndarray:
    """The indices of a greedy farthest-point coreset of ratio of the rows, chosen on a seeded Gaussian projection."""
    count = max(1, round(len(features) * ratio))
    projection = np.random.default_rng(seed).standard_normal((features.shape[1], PROJECTION), dtype=np.float32)
    projected = np.empty((len(features), PROJECTION), dtype=np.float32)
    for start in range(0, len(features), 65536):
        projected[start : start + 65536] = features[start : start + 65536].astype(np.float32) @ projection
    selected = np.empty(count, dtype=np.int64)
    selected[0] = seed % len(features)
    # |p - x|^2 = |p|^2 + |x|^2 - 2 p.x: one matrix-vector product per pick, without a copy of the projection.
    norms = np.einsum("ij,ij->i", projected, projected)
    nearest = norms + norms[selected[0]] - 2 * (projected @ projected[selected[0]])
    nearest[selected[0]] = 0
    for index in range(1, count):
        selected[index] = int(np.argmax(nearest))
        np.minimum(nearest, norms + norms[selected[index]] - 2 * (projected @ projected[selected[index]]), out=nearest)
        # The expansion leaves rounding error in a picked row's own distance, which could pick it again.
        nearest[selected[: index + 1]] = 0
    return selected


def squared_distances(queries: np.ndarray, bank: np.ndarray, bank_norms: np.ndarray) -> np.ndarray:
    """The squared Euclidean distance of each query row to each bank row, one TILE of the bank at a time."""
    result = np.empty((len(queries), len(bank)), dtype=np.float32)
    query_norms = np.einsum("ij,ij->i", queries, queries)[:, None]
    for start in range(0, len(bank), TILE):
        products = np.einsum("ij,kj->ik", queries, bank[start : start + TILE])
        result[:, start : start + TILE] = query_norms + bank_norms[start : start + TILE] - 2 * products
    return np.maximum(result, 0, out=result)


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


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """The area under the ROC curve: the chance a defective image outscores a good one, ties counting half."""
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    for value in np.unique(scores):
        tied = scores == value
        ranks[tied] = ranks[tied].mean()
    positives = int(labels.sum())
    negatives = len(labels) - positives
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def score_category(dataset: Path, category: str, extract: Extract) -> dict[str, Any]:
    """Build the category's bank from its train images and score its test images."""
    train, test, labels = category_images(dataset, category)
    features = extract_all(extract, train)
    bank = features[coreset(features, CORESET_RATIO, SEED)].astype(np.float32)
    del features
    bank_norms = np.einsum("ij,ij->i", bank, bank)
    images = prefetched(lambda path: preprocess_image(path.read_bytes()), test)
    # numpy releases the GIL inside einsum, so test images score on every core while the next one runs.
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        futures = [pool.submit(image_score, extract(image).astype(np.float32), bank, bank_norms) for image in images]
        scores = np.asarray([future.result() for future in futures])
    return {"auroc": auroc(scores, labels), "train_images": len(train), "test_images": len(test), "bank": len(bank)}


def mpk_features(mpk: Path) -> Extract:
    """Run the MPK on the board and return each image's patch features."""
    # Imported here: a host that scores the FP32 baseline has no PyNeat.
    import pyneat

    model = pyneat.Model(str(mpk))
    runner = None

    def extract(image: np.ndarray) -> np.ndarray:
        nonlocal runner
        tensor = pyneat.Tensor.from_numpy(image, copy=False)
        if runner is None:
            runner = model.build([tensor])
        (output,) = runner.run([tensor], timeout_ms=120000)
        return decode(output.to_numpy(copy=True))

    return extract


def evaluate(dataset: Path, extract: Extract, limit: int | None = None) -> dict[str, Any]:
    """Score extract on MVTec AD or its --limit sample of categories, as model_report expects a dataset's result."""
    available = categories(dataset)
    evaluated = subset.sample(available, limit)
    started = time.monotonic()
    per_category = {}
    for category in evaluated:
        per_category[category] = score_category(dataset, category, extract)
        log(f"{category}: image AUROC {per_category[category]['auroc']:.4f}, {time.monotonic() - started:.0f} s")
    return {
        "metrics": {"image_auroc": float(np.mean([result["auroc"] for result in per_category.values()]))},
        "split": "test",
        "evaluated_samples": len(evaluated),
        "available_samples": len(available),
        "details": {
            "protocol": "PatchCore per category: train/good memory bank, Eq. 7 image score, mean of category AUROCs",
            "coreset_ratio": CORESET_RATIO,
            "neighbours": NEIGHBOURS,
            "categories": {
                category: {**result, "auroc": round(result["auroc"], 4)} for category, result in per_category.items()
            },
            "inference_seconds": round(time.monotonic() - started, 1),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="mvtec-ad-full=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many whole categories")
    # The accuracy runner passes the package's resources, here only the license. The measurement reads none of them.
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)
    dataset_id, dataset_dir = args.dataset.split("=", 1)

    result = evaluate(Path(dataset_dir), mpk_features(parse_mpks(args.mpk)), args.limit)
    report = model_report.from_accuracy({dataset_id: result})
    report.save(args.output)
    print(json.dumps({name: round(value, 4) for name, value in result["metrics"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
