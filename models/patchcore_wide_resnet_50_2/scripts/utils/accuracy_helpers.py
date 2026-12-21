"""Provide accuracy.py with MVTec AD category parsing, PatchCore's coreset selection, tiled distances and AUROC.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# The coreset is chosen on a random projection of the features to this many dimensions, which keeps the greedy
# selection affordable on the board's CPU; the paper and anomalib project the same way before the selection.
PROJECTION = 128
# Bank patches compared at once, so a tile of the bank and the 784 query patches fit the CPU cache. The board's numpy
# has no optimized BLAS; models/dinov3_convnext_tiny measured one large product there four times slower than einsum on
# tiles.
TILE = 512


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
