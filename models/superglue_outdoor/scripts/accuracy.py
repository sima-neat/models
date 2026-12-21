r"""Measure SuperGlue Outdoor's relative pose accuracy on the YFCC100M test pairs with its MPK on a Modalix board.

Run from /media/nvme/neat-tests/superglue_outdoor on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/superglue_outdoor/scripts/accuracy.py \
        --mpk model=build/superglue_outdoor/w8a8_mixed/model/superglue_outdoor_w8a8_mixed_mpk.tar.gz \
        --dataset yfcc100m-keypoints-val=/media/nvme/datasets/yfcc100m-keypoints-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

This is the outdoor evaluation of SuperGlue's README (match_pairs.py --eval) on 4000 image pairs of four YFCC100M
scenes. yfcc100m-keypoints val holds, for every image of yfcc100m val, the best 512 keypoints, scores and descriptors
of Magic Leap's SuperPoint FP32 ONNX on the image rotated by its pair's quarter turns and stretched to 640 x 480, and
yfcc100m's ground-truth intrinsics and relative poses. Only the matcher under test is compiled. The dataset decodes
SuperPoint as transformers does, with NMS radius 4, a 4-pixel border and keypoint threshold 0.0005, ten times below
the 0.005 default of transformers and match_pairs.py (sima-neat/dataset#36). For each pair the script runs the MPK,
extracts mutual matches after the Sinkhorn iterations, estimates the relative pose from them and scores it as
match_pairs.py does: the area under the pose-error curve at 5, 10 and 20 degrees, match precision and matching score.
A pair whose image has fewer than 512 keypoints is skipped, as the README tells applications to do. The sampling unit
is a usable pair, and --limit scores a seeded sample of them.
"""

from __future__ import annotations

import os

# Use one BLAS thread per product so Sinkhorn and the pose scorers can run concurrently.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np
from inference import Features, Matches, SuperglueOutdoor
from model_inputs import subset
from model_inputs.package import model_package
from utils.accuracy_helpers import (
    Dataset,
    Images,
    Pairs,
    log_progress,
    parse_args,
    parse_mpks,
    parse_pair_ground_truth,
    read_images,
    read_pairs,
    save_report,
    scored,
)

DATASET = "yfcc100m-keypoints-val"
PAIRS_FILE = "annotations/pairs_val.txt"
IMAGES_FILE = "annotations/images.txt"
SPLIT = "val"
KEYPOINTS = SuperglueOutdoor.KEYPOINTS
DESCRIPTOR_SIZE = SuperglueOutdoor.DESCRIPTOR_SIZE
PAIRS = 4_000
# Threads scoring finished pairs, one per logical CPU: a pair's RANSAC takes far longer than its model run.
SCORERS = os.cpu_count() or 1
SUPERPOINT_WIDTH, SUPERPOINT_HEIGHT = SuperglueOutdoor.IMAGE_SIZE
# match_pairs.py counts an epipolar error below 5e-4 as correct and uses a 1-pixel RANSAC threshold.
POSE_PIXELS = 1.0
RANSAC_CONFIDENCE = 0.99999
EPIPOLAR_THRESHOLD = 5e-4
AUC_DEGREES = (5, 10, 20)

Infer = Callable[[Features, Features], Matches]


def image_features(images: Images, image: int) -> Features:
    """One stored image's unpadded keypoints, scores and descriptors as matcher Features."""
    count = images.counts[image]

    return Features(
        images.keypoints[image, :count],
        images.scores[image, :count].astype(np.float32, copy=False),
        images.descriptors[image, :count].astype(np.float32, copy=False),
        SuperglueOutdoor.IMAGE_SIZE,
    )


def load_dataset(directory: Path) -> Dataset:
    """Every image's stored SuperPoint keypoints, and each pair's intrinsics and pose mapped onto the resized, rotated
    inputs the keypoints refer to."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    identity = manifest.get("id"), manifest.get("variant"), manifest.get("keypoints")
    if identity != ("yfcc100m-keypoints", SPLIT, KEYPOINTS):
        raise SystemExit(f"{directory} is not the {DATASET} dataset with {KEYPOINTS} keypoints per image")

    lines = read_pairs(directory, PAIRS_FILE, PAIRS)
    images, original_sizes = read_images(directory, IMAGES_FILE, SPLIT, KEYPOINTS, DESCRIPTOR_SIZE)
    pair_images, intrinsics, poses = parse_pair_ground_truth(
        lines, images, original_sizes, SuperglueOutdoor.IMAGE_SIZE, IMAGES_FILE
    )
    usable = (images.counts[pair_images] >= KEYPOINTS).all(1)

    return Dataset(images, Pairs(pair_images, intrinsics, poses, usable))


def usable_pairs(dataset: Dataset) -> list[int]:
    """The pairs the evaluation scores: those whose images both have KEYPOINTS keypoints."""
    return [pair for pair in range(PAIRS) if dataset.pairs.usable[pair]]


def _normalize(points: np.ndarray, K: np.ndarray) -> np.ndarray:
    return (points - K[[0, 1], [2, 2]][None]) / K[[0, 1], [0, 1]][None]


def estimate_pose(points0: np.ndarray, points1: np.ndarray, K0: np.ndarray, K1: np.ndarray):
    """SuperGlue's utils.estimate_pose: the essential matrix by RANSAC, then the pose with the most inliers."""
    if len(points0) < 5:
        return None

    f_mean = np.mean([K0[0, 0], K1[1, 1], K0[0, 0], K1[1, 1]])
    points0, points1 = _normalize(points0, K0), _normalize(points1, K1)

    # A fixed seed keeps the RANSAC sample reproducible.
    cv2.setRNGSeed(0)
    E, mask = cv2.findEssentialMat(
        points0, points1, np.eye(3), threshold=POSE_PIXELS / f_mean, prob=RANSAC_CONFIDENCE, method=cv2.RANSAC
    )
    if E is None:
        return None

    best, pose = 0, None
    for candidate in np.split(E, len(E) / 3):
        # OpenCV 4.11-4.14 return (inliers, R, t, mask) for this call. The first three are the same in every overload.
        inliers, R, t = cv2.recoverPose(candidate, points0, points1, np.eye(3), 1e9, mask=mask)[:3]
        if inliers > best:
            best, pose = inliers, (R, t[:, 0])

    return pose


def epipolar_errors(
    points0: np.ndarray, points1: np.ndarray, T_0to1: np.ndarray, K0: np.ndarray, K1: np.ndarray
) -> np.ndarray:
    """SuperGlue's utils.compute_epipolar_error: the symmetric epipolar distance in normalized coordinates."""
    points0 = np.hstack([_normalize(points0, K0), np.ones((len(points0), 1))])
    points1 = np.hstack([_normalize(points1, K1), np.ones((len(points1), 1))])

    t0, t1, t2 = T_0to1[:3, 3]
    E = np.array([[0, -t2, t1], [t2, 0, -t0], [-t1, t0, 0]]) @ T_0to1[:3, :3]
    Ep0, Etp1 = points0 @ E.T, points1 @ E
    p1Ep0 = np.sum(points1 * Ep0, -1)

    return p1Ep0**2 * (1.0 / (Ep0[:, 0] ** 2 + Ep0[:, 1] ** 2) + 1.0 / (Etp1[:, 0] ** 2 + Etp1[:, 1] ** 2))


def pose_error(T_0to1: np.ndarray, R: np.ndarray, t: np.ndarray) -> float:
    """SuperGlue's compute_pose_error, reduced as match_pairs.py does: the larger of the two angular errors."""
    t_gt = T_0to1[:3, 3]
    error_t = np.rad2deg(np.arccos(np.clip(np.dot(t, t_gt) / (np.linalg.norm(t) * np.linalg.norm(t_gt)), -1.0, 1.0)))
    error_t = min(error_t, 180 - error_t)

    cos = np.clip((np.trace(T_0to1[:3, :3].T @ R) - 1) / 2, -1.0, 1.0)

    return float(max(error_t, np.rad2deg(np.abs(np.arccos(cos)))))


def pose_auc(errors: Sequence[float], thresholds: Sequence[float] = AUC_DEGREES) -> list[float]:
    """SuperGlue's utils.pose_auc: the area under the recall curve of the pose error up to each threshold."""
    errors = np.sort(np.asarray(errors, dtype=np.float64))
    recall = np.r_[0.0, (np.arange(len(errors)) + 1) / len(errors)]
    errors = np.r_[0.0, errors]

    aucs = []
    for threshold in thresholds:
        last = np.searchsorted(errors, threshold)
        r = np.r_[recall[:last], recall[last - 1]]
        e = np.r_[errors[:last], threshold]
        # The trapezoid rule, as np.trapz computes it.
        aucs.append(float(np.sum((e[1:] - e[:-1]) * (r[1:] + r[:-1]) / 2) / threshold))

    return aucs


def score_pair(matches: Matches, dataset: Dataset, pair: int) -> dict[str, float]:
    """Score the public matches and their estimated pose as match_pairs.py does."""
    image0, image1 = dataset.pairs.images[pair]
    K0, K1 = dataset.pairs.intrinsics[pair]
    T_0to1 = dataset.pairs.poses[pair]

    points0 = dataset.images.keypoints[image0, matches.indices[:, 0]].astype(np.float64)
    points1 = dataset.images.keypoints[image1, matches.indices[:, 1]].astype(np.float64)

    correct = epipolar_errors(points0, points1, T_0to1, K0, K1) < EPIPOLAR_THRESHOLD
    pose = estimate_pose(points0, points1, K0, K1)

    return {
        "pose_error": np.inf if pose is None else pose_error(T_0to1, *pose),
        "precision": float(correct.mean()) if len(correct) else 0.0,
        "matching_score": float(correct.sum()) / KEYPOINTS,
        "matches": float(len(matches.indices)),
    }


def pair_scores(dataset: Dataset, pairs: Sequence[int], infer: Infer) -> Iterator[dict[str, float]]:
    """Match one pair at a time while the scorer threads estimate earlier poses in parallel.

    The pairs stay on infer() rather than a push/pull queue: a queue would copy infer()'s couplings shape and
    finiteness checks, which the class keeps inline, and the inputs are already in memory, so there is nothing to
    prefetch.
    """

    def matched() -> Iterator[tuple[Matches, Dataset, int]]:
        for pair in pairs:
            image_a, image_b = dataset.pairs.images[pair]
            yield infer(image_features(dataset.images, image_a), image_features(dataset.images, image_b)), dataset, pair

    return scored(score_pair, matched(), SCORERS)


def evaluate(dataset: Dataset, pairs: Sequence[int], infer: Infer) -> tuple[dict[str, float], dict[str, float]]:
    rows = []
    started = time.monotonic()
    for count, row in enumerate(pair_scores(dataset, pairs, infer), start=1):
        rows.append(row)
        log_progress(count, len(pairs), started)

    if not rows:
        raise ValueError(f"cannot score pose AUC without usable pairs in {DATASET}")

    aucs = pose_auc([row["pose_error"] for row in rows])
    metrics = {f"pose_auc_{degrees}": auc for degrees, auc in zip(AUC_DEGREES, aucs)}
    metrics["match_precision"] = float(np.mean([row["precision"] for row in rows]))
    metrics["matching_score"] = float(np.mean([row["matching_score"] for row in rows]))

    return metrics, {"matches": round(float(np.mean([row["matches"] for row in rows])), 1)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, __doc__, DATASET)
    mpk = parse_mpks(args.mpk)
    dataset = load_dataset(args.dataset_dir)
    usable = usable_pairs(dataset)
    pairs = subset.sample(usable, args.limit)

    with (
        model_package("superglue_outdoor", {"model": mpk}) as model_package_dir,
        SuperglueOutdoor(model_package_dir) as matcher,
    ):
        started = time.monotonic()
        metrics, totals = evaluate(dataset, pairs, matcher.infer)
        elapsed = time.monotonic() - started

    details = {
        "keypoints": f"SuperPoint FP32 at {SUPERPOINT_WIDTH}x{SUPERPOINT_HEIGHT}, best {KEYPOINTS}",
        "skipped_pairs": PAIRS - len(usable),
        "matches_per_pair": totals["matches"],
        "seconds": round(elapsed, 1),
    }
    save_report(
        args,
        metrics,
        split=SPLIT,
        evaluated_samples=len(pairs),
        available_samples=len(usable),
        details=details,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
