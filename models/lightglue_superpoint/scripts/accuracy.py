r"""Measure LightGlue's relative pose AUC on yfcc100m-keypoints val with its MPK on a Modalix board.

Run from /media/nvme/neat-tests/lightglue_superpoint on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/lightglue_superpoint/scripts/accuracy.py \
        --mpk model=build/lightglue_superpoint/w8a8_mixed/model/lightglue_superpoint_w8a8_mixed_mpk.tar.gz \
        --dataset yfcc100m-keypoints-val=/media/nvme/datasets/yfcc100m-keypoints-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 100 for a quick trial on a seeded subset.

Each val pair's SuperPoint keypoints get the matches infer() returns. The relative pose comes from the matched
keypoints, in each image's original pixels: RANSAC on the essential matrix with a 1-pixel threshold, then the
decomposition that keeps the most matches in front of both cameras. A pair's pose error is the larger of the rotation
and translation angle errors, infinite without a pose, and pose_auc_N is the area under the recall of the pose error up
to N degrees, as SuperGlue's paper evaluates YFCC100M. The sampling unit is a usable pair, and --limit scores a seeded
sample of them. The matcher takes 512 real keypoints per image, so pairs with an image of fewer are left out: one val
image has 511, in 22 of the 4,000 pairs.

Source: SuperGlue's match_pairs.py --eval and utils.py, github.com/magicleap/SuperGluePretrainedNetwork.
fp32_baseline_accuracy.py scores the FP32 ONNX with this script's evaluate(), one pair at a time.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import model_report
import numpy as np
from calibration import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    Pair,
    dataset_root,
    features,
    pairs_file,
    split_of,
    usable_pairs,
)
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log

# Host scoring can load without the DevKit runtime.
try:
    import pyneat
    from inference import Features, LightglueSuperpoint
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
PULL_TIMEOUT_MS = 120_000

# A pairs line: both image names, both rotations, both 3x3 intrinsics and the 4x4 pose from image 0 to image 1.
PAIR_FIELDS = 38

# The dataset stores keypoints and descriptors in separate arrays for each image.
ImageFeatures = tuple[np.ndarray, np.ndarray]
MatchIndices = Callable[[ImageFeatures, ImageFeatures], np.ndarray]
# A pair, both images' keypoints and its matched keypoint indices, in that order.
MatchedPair = tuple[Pair, tuple[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Image:
    """An image's original size and the quarter turns its SuperPoint input was rotated by."""

    width: int
    height: int
    rotation: int


@dataclass(frozen=True)
class GroundTruth:
    """A pair's ground truth: each image's intrinsics, at its original size, and the pose from image 0 to image 1."""

    intrinsics0: np.ndarray
    intrinsics1: np.ndarray
    pose: np.ndarray


def read_images(root: Path) -> dict[str, Image]:
    images = {}
    for line in (root / "annotations" / "images.txt").read_text(encoding="utf-8").splitlines():
        name, width, height, rotation, _ = line.split()
        images[name] = Image(int(width), int(height), int(rotation) % 4)
    return images


def read_ground_truth(root: Path) -> dict[Pair, GroundTruth]:
    truths = {}
    for line in pairs_file(root).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != PAIR_FIELDS:
            raise ValueError(f"a pairs line has {len(fields)} fields, expected {PAIR_FIELDS}: {line[:80]}")
        # images.txt holds each image's rotation; the ground truth is the unrotated images'.
        values = np.asarray(fields[4:], np.float64)
        truths[Pair(fields[0], fields[1])] = GroundTruth(
            values[:9].reshape(3, 3), values[9:18].reshape(3, 3), values[18:].reshape(4, 4))
    return truths


def original_pixels(keypoints: np.ndarray, image: Image) -> np.ndarray:
    """Keypoints in pixels of SuperPoint's 640x480 input, in pixels of the original image. The input is the image
    stretched to 640x480, or for an odd number of quarter turns to 480x640, then turned as numpy's rot90 turns it; the
    turns are undone before the stretch."""
    x, y = keypoints[:, 0], keypoints[:, 1]
    width, height = (IMAGE_HEIGHT, IMAGE_WIDTH) if image.rotation % 2 else (IMAGE_WIDTH, IMAGE_HEIGHT)
    if image.rotation == 1:
        x, y = width - 1 - y, x
    elif image.rotation == 2:
        x, y = width - 1 - x, height - 1 - y
    elif image.rotation == 3:
        x, y = y, height - 1 - x
    return np.stack([x * image.width / width, y * image.height / height], 1)


def ransac_threshold(truth: GroundTruth, image0: Image, image1: Image) -> float:
    """RANSAC_PIXELS pixels of SuperPoint's input, in normalized image coordinates: the pixel over the focal lengths
    of both images' intrinsics, scaled as the images were stretched to the input."""
    focals = []
    for intrinsics, image in ((truth.intrinsics0, image0), (truth.intrinsics1, image1)):
        width, height = (IMAGE_HEIGHT, IMAGE_WIDTH) if image.rotation % 2 else (IMAGE_WIDTH, IMAGE_HEIGHT)
        focals += [intrinsics[0, 0] * width / image.width, intrinsics[1, 1] * height / image.height]
    return RANSAC_PIXELS / float(np.mean(focals))


def estimate_pose(points0: np.ndarray, points1: np.ndarray, intrinsics0: np.ndarray, intrinsics1: np.ndarray,
                  threshold: float) -> tuple[np.ndarray, np.ndarray] | None:
    """The rotation and unit translation from image 0 to image 1, from matched points in the original images' pixels,
    or None when the matches give no pose. The RANSAC threshold is in normalized image coordinates."""
    if len(points0) < MIN_MATCHES:
        return None
    normalized0 = (points0 - intrinsics0[[0, 1], [2, 2]]) / intrinsics0[[0, 1], [0, 1]]
    normalized1 = (points1 - intrinsics1[[0, 1], [2, 2]]) / intrinsics1[[0, 1], [0, 1]]
    essential, inliers = cv2.findEssentialMat(normalized0, normalized1, np.eye(3), method=cv2.RANSAC,
                                              prob=RANSAC_CONFIDENCE, threshold=threshold)
    if essential is None:
        return None
    best, pose = 0, None
    # findEssentialMat may return several solutions stacked as 3x3 blocks.
    for candidate in np.split(essential, len(essential) // 3):
        count, rotation, translation, _ = cv2.recoverPose(candidate, normalized0, normalized1, np.eye(3), 1e9,
                                                         mask=inliers.copy())[:4]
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
    """Each pair matched by match_indices, one pair at a time, in pair order."""
    for pair in pairs:
        image0, image1 = features(root, pair.name0), features(root, pair.name1)
        yield pair, (image0[0], image1[0]), match_indices(image0, image1)


def predict(
    matcher: LightglueSuperpoint, root: Path, pairs: Sequence[Pair], runners: contextlib.ExitStack
) -> Iterator[MatchedPair]:
    """Queue the pairs on the matcher's configured model and yield each pair's matches in pair order.

    The runner returns outputs in push order, so each output belongs to the oldest pair in flight. A pair keeps its
    input tensors until its output arrives, because the runner may still read them. The caller closes the runner after
    scoring, outside the prediction timer.
    """
    def collect() -> MatchedPair:
        pair, keypoints, _ = in_flight[0]
        sample = runner.pull(PULL_TIMEOUT_MS)
        if sample is None or not sample.tensors:
            raise RuntimeError(f"no output for pair {pair.name0} {pair.name1} within {PULL_TIMEOUT_MS} ms")

        if len(sample.tensors) != 1:
            raise RuntimeError(f"expected one LightGlue assignment tensor, got {len(sample.tensors)}")

        matches = matcher._matches(sample.tensors[0].to_numpy(copy=True))
        in_flight.popleft()

        return pair, keypoints, matches.indices

    options = pyneat.RunOptions()
    options.queue_depth = QUEUE_DEPTH

    in_flight: deque = deque()
    runner = None

    for pair in pairs:
        image0, image1 = features(root, pair.name0), features(root, pair.name1)
        features0 = Features(*image0, image_size=(IMAGE_WIDTH, IMAGE_HEIGHT))
        features1 = Features(*image1, image_size=(IMAGE_WIDTH, IMAGE_HEIGHT))
        tensors = matcher.input_tensors(features0, features1)
        if runner is None:
            runner = matcher.model.build(tensors, run_options=options)
            runners.callback(runner.close)

        if len(in_flight) == QUEUE_DEPTH:
            yield collect()

        if not runner.push(tensors):
            raise RuntimeError(f"the runner rejected pair {pair.name0} {pair.name1}")
        in_flight.append((pair, (image0[0], image1[0]), tensors))

    if runner is not None:
        runner.close_input()
        while in_flight:
            yield collect()


def pair_errors(root: Path, matched: Iterable[MatchedPair]) -> Iterator[tuple[float, int]]:
    """Each matched pair's pose error and match count, in pair order. The scorer threads work on earlier pairs while
    the next pair is matched."""
    images, truths = read_images(root), read_ground_truth(root)

    with ThreadPoolExecutor(SCORERS) as scorers:
        pending: deque = deque()
        for pair, keypoints, indices in matched:
            pending.append(scorers.submit(pair_error, images, pair, truths[pair], keypoints, indices))

            # Bound the number of pairs held in memory when the scorers fall behind.
            if len(pending) > 2 * SCORERS:
                yield pending.popleft().result()

        while pending:
            yield pending.popleft().result()


def score(root: Path, pairs: Sequence[Pair], matched: Iterable[MatchedPair]) -> tuple[dict[str, float], float]:
    """The pairs' pose AUC metrics and mean match count, from each pair's matches in pair order."""
    errors, match_counts = [], []
    started = time.monotonic()

    for count, (error, matches) in enumerate(pair_errors(root, matched), start=1):
        errors.append(error)
        match_counts.append(matches)

        if count == 1 or count % 500 == 0 or count == len(pairs):
            ms_per_pair = (time.monotonic() - started) * 1000 / count
            log(f"{count}/{len(pairs)} pairs, {ms_per_pair:.0f} ms/pair")

    if not errors:
        raise ValueError(f"cannot score pose AUC without usable pairs in {root}")

    if len(errors) != len(pairs):
        raise RuntimeError(f"scored {len(errors)} of {len(pairs)} pairs")

    metrics = {f"pose_auc_{threshold}": auc for threshold, auc in zip(THRESHOLDS, pose_auc(errors))}

    return metrics, float(np.mean(match_counts))


def evaluate(root: Path, pairs: Sequence[Pair], match_indices: MatchIndices) -> tuple[dict[str, float], float]:
    """The pairs' pose AUC metrics and mean match count, matching one pair at a time with match_indices."""
    return score(root, pairs, matched_pairs(root, pairs, match_indices))


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="yfcc100m-keypoints-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many usable pairs")
    args = parser.parse_args(argv)

    args.dataset_id, _, directory = args.dataset.partition("=")
    if not args.dataset_id or not directory:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_dir = Path(directory)

    return args


def load_dataset(directory: Path, limit: int | None) -> tuple[Path, list[Pair], int]:
    """Sample only pairs that have the required keypoint count in both images."""
    root = dataset_root(directory)
    usable = usable_pairs(root)
    pairs = subset.sample(usable, limit)

    return root, pairs, len(usable)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpk = parse_mpks(args.mpk)
    root, pairs, available = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("lightglue_superpoint", {"model": mpk}) as model_package_dir,
        LightglueSuperpoint(model_package_dir) as matcher,
        contextlib.ExitStack() as runners,
    ):
        started = time.monotonic()
        metrics, mean_matches = score(root, pairs, predict(matcher, root, pairs, runners))
        elapsed = time.monotonic() - started

    report = model_report.from_accuracy({
        args.dataset_id: {
            "metrics": metrics,
            "split": split_of(root),
            "evaluated_samples": len(pairs),
            "available_samples": available,
            "details": {"inference_seconds": round(elapsed, 1), "mean_matches": round(mean_matches, 1)},
        },
    })
    report.save(args.output)

    measured = report.document["datasets"][args.dataset_id]["metrics"]
    rounded = {name: round(value, 4) for name, value in measured.items()}
    print(json.dumps(rounded))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
