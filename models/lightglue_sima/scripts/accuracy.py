"""Score LightGlue SiMa's relative pose AUC on each accuracy dataset on a DevKit.

See docs/getting-started.md for DevKit setup. Estimates relative pose from matched SuperPoint Open keypoints (512 per
image) with essential-matrix RANSAC (1 px threshold) and reports pose_auc_5, pose_auc_10, and pose_auc_20 over usable
pairs (4,000 in yfcc100m-superpoint-open val; 3,545 of 5,095 in drone-airfield-renders-superpoint-open-magicleapdemo
val, following SuperGlue's match_pairs.py protocol).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import cv2
import model_report
import numpy as np
from calibration import IMAGE_HEIGHT, IMAGE_WIDTH, Pair, dataset_root, features, split_of, usable_pairs
from model_inputs import subset
from model_inputs.package import model_package
from model_report.accuracy import RunnerQueue, log_progress, parse_mpk
from utils.accuracy_helpers import (
    GroundTruth,
    Image,
    original_pixels,
    read_ground_truth,
    read_images,
    scored,
)

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import Features, LightglueSima
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

THRESHOLDS = (5, 10, 20)
RANSAC_PIXELS = 1.0
RANSAC_CONFIDENCE = 0.99999
# The fewest matches an essential matrix is estimated from.
MIN_MATCHES = 5
# Threads scoring finished pairs, one per logical CPU: a pair's RANSAC takes far longer than its model run.
SCORERS = os.cpu_count() or 1
# Overlap matcher work with pose scoring while holding at most four pairs of descriptors.
QUEUE_DEPTH = 4

# The dataset stores keypoints and descriptors in separate arrays for each image.
ImageFeatures = tuple[np.ndarray, np.ndarray]
MatchIndices = Callable[[ImageFeatures, ImageFeatures], np.ndarray]
# A pair, both images' keypoints and its matched keypoint indices, in that order.
MatchedPair = tuple[Pair, tuple[np.ndarray, np.ndarray], np.ndarray]


def ransac_threshold(truth: GroundTruth, image0: Image, image1: Image) -> float:
    """RANSAC_PIXELS pixels of SuperPoint's input, in normalized image coordinates: the pixel over the focal lengths
    of both images' intrinsics, scaled as the images were stretched to the input."""
    focals = []
    for intrinsics, image in ((truth.intrinsics0, image0), (truth.intrinsics1, image1)):
        width, height = (IMAGE_HEIGHT, IMAGE_WIDTH) if image.rotation % 2 else (IMAGE_WIDTH, IMAGE_HEIGHT)
        focals += [intrinsics[0, 0] * width / image.width, intrinsics[1, 1] * height / image.height]
    return RANSAC_PIXELS / float(np.mean(focals))


def estimate_pose(
    points0: np.ndarray, points1: np.ndarray, intrinsics0: np.ndarray, intrinsics1: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """The rotation and unit translation from image 0 to image 1, from matched points in the original images' pixels,
    or None when the matches give no pose. The RANSAC threshold is in normalized image coordinates."""
    if len(points0) < MIN_MATCHES:
        return None
    normalized0 = (points0 - intrinsics0[[0, 1], [2, 2]]) / intrinsics0[[0, 1], [0, 1]]
    normalized1 = (points1 - intrinsics1[[0, 1], [2, 2]]) / intrinsics1[[0, 1], [0, 1]]
    essential, inliers = cv2.findEssentialMat(
        normalized0, normalized1, np.eye(3), method=cv2.RANSAC, prob=RANSAC_CONFIDENCE, threshold=threshold
    )
    if essential is None:
        return None
    best, pose = 0, None
    # findEssentialMat may return several solutions stacked as 3x3 blocks.
    for candidate in np.split(essential, len(essential) // 3):
        count, rotation, translation, _ = cv2.recoverPose(
            candidate, normalized0, normalized1, np.eye(3), 1e9, mask=inliers.copy()
        )[:4]
        if count > best:
            best, pose = count, (rotation, translation[:, 0])
    return pose


def angle_degrees(cosine: float) -> float:
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))))


def pose_error(truth: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> float:
    """The larger of the rotation error and the translation direction error, in degrees. An essential matrix fixes
    the translation only up to sign, so a translation error above 90 degrees counts from the opposite direction."""
    true_rotation, true_translation = truth[:3, :3], truth[:3, 3]
    rotation_error = angle_degrees((np.trace(true_rotation.T @ rotation) - 1) / 2)
    norm = np.linalg.norm(translation) * np.linalg.norm(true_translation)
    translation_error = angle_degrees(np.dot(translation, true_translation) / norm)
    return max(rotation_error, min(translation_error, 180 - translation_error))


def pose_auc(errors: list[float], thresholds: tuple[int, ...] = THRESHOLDS) -> list[float]:
    """The area under the recall of the pose errors up to each threshold, normalized to [0, 1]."""
    errors = np.sort(np.asarray(errors, np.float64))
    recall = np.arange(1, len(errors) + 1) / len(errors)
    errors, recall = np.concatenate([[0.0], errors]), np.concatenate([[0.0], recall])
    areas = []
    for threshold in thresholds:
        last = int(np.searchsorted(errors, threshold))
        curve = np.concatenate([recall[:last], [recall[last - 1]]])
        steps = np.concatenate([errors[:last], [threshold]])
        areas.append(float(np.sum((steps[1:] - steps[:-1]) * (curve[1:] + curve[:-1]) / 2) / threshold))
    return areas


def pair_error(
    images: dict[str, Image],
    pair: Pair,
    truth: GroundTruth,
    keypoints: tuple[np.ndarray, np.ndarray],
    matched: np.ndarray,
) -> tuple[float, int]:
    """One pair's pose error and match count, from both images' keypoints and matched indices."""
    first, second = images[pair.name0], images[pair.name1]
    points0 = original_pixels(keypoints[0][matched[:, 0]], first)
    points1 = original_pixels(keypoints[1][matched[:, 1]], second)

    threshold = ransac_threshold(truth, first, second)
    pose = estimate_pose(points0, points1, truth.intrinsics0, truth.intrinsics1, threshold)
    error = np.inf if pose is None else pose_error(truth.pose, *pose)

    return error, len(matched)


def matched_pairs(root: Path, pairs: Sequence[Pair], match_indices: MatchIndices) -> Iterator[MatchedPair]:
    for pair in pairs:
        image0, image1 = features(root, pair.name0), features(root, pair.name1)
        yield pair, (image0[0], image1[0]), match_indices(image0, image1)


def predict(matcher: LightglueSima, root: Path, pairs: Sequence[Pair], queue: RunnerQueue) -> Iterator[MatchedPair]:
    def collect() -> MatchedPair:
        (pair, keypoints), sample = queue.pull()
        if len(sample.tensors) != 1:
            raise RuntimeError(f"expected one LightGlue assignment tensor, got {len(sample.tensors)}")

        matches = matcher._matches(sample.tensors[0].to_numpy(copy=True))

        return pair, keypoints, matches.indices

    for pair in pairs:
        image0, image1 = features(root, pair.name0), features(root, pair.name1)
        features0 = Features(*image0, image_size=(IMAGE_WIDTH, IMAGE_HEIGHT))
        features1 = Features(*image1, image_size=(IMAGE_WIDTH, IMAGE_HEIGHT))
        tensors = matcher.input_tensors(features0, features1)

        if queue.full:
            yield collect()
        queue.push(tensors, (pair, (image0[0], image1[0])))

    queue.close_input()
    while queue.in_flight:
        yield collect()


def pair_errors(root: Path, matched: Iterable[MatchedPair]) -> Iterator[tuple[float, int]]:
    images, truths = read_images(root), read_ground_truth(root)
    items = ((images, pair, truths[pair], keypoints, indices) for pair, keypoints, indices in matched)

    return scored(pair_error, items, SCORERS)


def score(root: Path, pairs: Sequence[Pair], matched: Iterable[MatchedPair]) -> tuple[dict[str, float], float]:
    errors, match_counts = [], []
    started = time.monotonic()

    for count, (error, matches) in enumerate(pair_errors(root, matched), start=1):
        errors.append(error)
        match_counts.append(matches)
        log_progress(count, len(pairs), started, every=500, unit="pairs")

    if not errors:
        raise ValueError(f"cannot score pose AUC without usable pairs in {root}")

    if len(errors) != len(pairs):
        raise RuntimeError(f"scored {len(errors)} of {len(pairs)} pairs")

    metrics = {f"pose_auc_{threshold}": auc for threshold, auc in zip(THRESHOLDS, pose_auc(errors))}

    return metrics, float(np.mean(match_counts))


def evaluate(root: Path, pairs: Sequence[Pair], match_indices: MatchIndices) -> tuple[dict[str, float], float]:
    return score(root, pairs, matched_pairs(root, pairs, match_indices))


def load_dataset(directory: Path, limit: int | None) -> tuple[Path, list[Pair], int]:
    root = dataset_root(directory)
    usable = usable_pairs(root)
    pairs = subset.sample(usable, limit)

    return root, pairs, len(usable)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<compiled archive>")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="<dataset-id>=<extracted directory>, once per accuracy dataset",
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many usable pairs per dataset")
    parser.add_argument("--resources", type=Path, help="directory holding package runtime files or licenses")
    args = parser.parse_args(argv)
    datasets: dict[str, Path] = {}
    for entry in args.dataset:
        if "=" not in entry:
            parser.error("--dataset must be <id>=<extracted directory>")
        dataset_id, dataset_dir = entry.split("=", 1)
        if not dataset_id or not dataset_dir:
            parser.error("--dataset must be <id>=<extracted directory>")
        if dataset_id in datasets:
            parser.error("--dataset names a dataset twice")
        datasets[dataset_id] = Path(dataset_dir)
    args.datasets = datasets

    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpk = parse_mpk(args.mpk)
    loaded = {dataset_id: load_dataset(dataset_dir, args.limit) for dataset_id, dataset_dir in args.datasets.items()}

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    results: dict[str, dict] = {}
    with (
        model_package("lightglue_sima", {"model": mpk}) as model_package_dir,
        LightglueSima(model_package_dir) as matcher,
    ):
        for dataset_id, (root, pairs, available) in loaded.items():
            model_report.log(f"{dataset_id}: {len(pairs)} of {available} usable pairs")
            with RunnerQueue(matcher.model, options) as queue:
                started = time.monotonic()
                metrics, mean_matches = score(root, pairs, predict(matcher, root, pairs, queue))
                elapsed = time.monotonic() - started
            results[dataset_id] = {
                "metrics": metrics,
                "split": split_of(root),
                "evaluated_samples": len(pairs),
                "available_samples": available,
                "details": {"inference_seconds": round(elapsed, 1), "mean_matches": round(mean_matches, 1)},
            }

    report = model_report.from_accuracy(results)
    report.save(args.output)
    measured = {
        dataset_id: {name: round(value, 4) for name, value in result["metrics"].items()}
        for dataset_id, result in report.document["datasets"].items()
    }
    print(json.dumps(measured))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
