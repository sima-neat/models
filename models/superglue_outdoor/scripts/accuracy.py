"""Measure SuperGlue Outdoor's relative pose accuracy on the YFCC100M test pairs with its MPK on a Modalix board.

This is the outdoor evaluation of SuperGlue's README (match_pairs.py --eval) on 4000 image pairs of four YFCC100M
scenes. yfcc100m-keypoints val holds, for every image of yfcc100m val, the best 512 keypoints, scores and descriptors
of Magic Leap's SuperPoint FP32 ONNX on the image rotated by its pair's quarter turns and stretched to 640 x 480, and
yfcc100m's ground-truth intrinsics and relative poses. So the matcher's inputs carry no quantization; only the matcher
under test is compiled. The dataset decodes SuperPoint as transformers does, with NMS radius 4, a 4-pixel border and
keypoint threshold 0.0005, ten times below the 0.005 default of transformers and match_pairs.py (sima-neat/dataset#36).
For each pair the script runs the MPK, extracts mutual matches after the Sinkhorn iterations,
estimates the relative pose from them and scores it as match_pairs.py does: the area under the pose-error curve at 5,
10 and 20 degrees, match precision and matching score. A pair whose image has fewer than 512 keypoints is skipped, as
the README tells applications to do.
"""

from __future__ import annotations

import os

# Each scorer thread runs its own small matrix-vector products; one BLAS thread per call keeps them from competing.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import model_report
import numpy as np
from model_inputs import subset
from model_report import log

DATASET = "yfcc100m-keypoints-val"
PAIRS_FILE = "annotations/pairs_val.txt"
IMAGES_FILE = "annotations/images.txt"
SPLIT = "val"
KEYPOINTS = 512
DESCRIPTOR_SIZE = 256
PAIRS = 4000
# Threads scoring finished pairs, one per logical CPU: a pair's RANSAC takes far longer than its model run.
SCORERS = os.cpu_count() or 1
# SuperPoint's input, which the stored keypoints' pixel coordinates refer to.
SUPERPOINT_WIDTH, SUPERPOINT_HEIGHT = 640, 480
# Mutual matches scoring at or below this are dropped, as in match_pairs.py.
MATCH_THRESHOLD = 0.2
# match_pairs.py's evaluation settings: 20 Sinkhorn iterations, a 1-pixel RANSAC threshold on the resized images,
# and a match counts as correct when its epipolar error is below 5e-4.
SINKHORN_ITERATIONS = 20
POSE_PIXELS = 1.0
RANSAC_CONFIDENCE = 0.99999
EPIPOLAR_THRESHOLD = 5e-4
AUC_DEGREES = (5, 10, 20)
METRICS = ("pose_auc_5", "pose_auc_10", "pose_auc_20", "match_precision", "matching_score")
# The MPK takes channels-last tensors in this order and returns the couplings channels-last, [1, 1, i, j]; Neat
# Core 0.5.0 drops the unit axis, [1, i, j].
INPUTS = {
    "keypoints0": (1, 1, KEYPOINTS, 2),
    "scores0": (1, 1, KEYPOINTS, 1),
    "descriptors0": (1, 1, KEYPOINTS, DESCRIPTOR_SIZE),
    "keypoints1": (1, 1, KEYPOINTS, 2),
    "scores1": (1, 1, KEYPOINTS, 1),
    "descriptors1": (1, 1, KEYPOINTS, DESCRIPTOR_SIZE),
}
OUTPUT_SHAPES = ((1, 1, KEYPOINTS + 1, KEYPOINTS + 1), (1, KEYPOINTS + 1, KEYPOINTS + 1))


# The application's CPU side of SuperGlue. performance.py keeps its own copy, which its tests compare with this one.

def normalize_keypoints(keypoints, width, height):
    """Map pixel (x, y) keypoints to SuperGlue's frame: centred on the image, divided by 0.7 times its longer side."""
    size = np.array([width, height], dtype=np.float64)
    return ((np.asarray(keypoints, dtype=np.float64) - size / 2) / (size.max() * 0.7)).astype(np.float32)


def log_sinkhorn(couplings, iterations):
    """Return the log optimal-transport matrix of [M+1, N+1] couplings, as SuperGlue's log_optimal_transport."""
    rows, columns = couplings.shape[-2] - 1, couplings.shape[-1] - 1
    normalization = -np.log(rows + columns)
    log_mu = np.concatenate([np.full(rows, normalization), [np.log(columns) + normalization]])
    log_nu = np.concatenate([np.full(columns, normalization), [np.log(rows) + normalization]])
    cost = np.asarray(couplings, dtype=np.float64).reshape(rows + 1, columns + 1)
    u, v = np.zeros_like(log_mu), np.zeros_like(log_nu)
    for _ in range(iterations):
        u = log_mu - _logsumexp(cost + v[None, :], axis=1)
        v = log_nu - _logsumexp(cost + u[:, None], axis=0)
    return cost + u[:, None] + v[None, :] - normalization


def _logsumexp(values, axis):
    top = values.max(axis=axis, keepdims=True)
    return (top + np.log(np.exp(values - top).sum(axis=axis, keepdims=True))).squeeze(axis)


def extract_matches(log_transport, threshold=0.0):
    """Return, for each image-0 keypoint, its mutual nearest image-1 keypoint (-1 when unmatched) and match score."""
    inner = log_transport[:-1, :-1]
    best0, best1 = inner.argmax(1), inner.argmax(0)
    mutual = best1[best0] == np.arange(len(best0))
    scores = np.where(mutual, np.exp(inner.max(1)), 0.0)
    valid = mutual & (scores > threshold)
    return np.where(valid, best0, -1), np.where(valid, scores, 0.0)


def sinkhorn_matches(couplings, iterations, threshold=0.0):
    """extract_matches(log_sinkhorn(couplings, iterations), threshold), computed in float32 without the log matrix.

    The same iterations in the linear domain: one exponential, shifted by the maximum to stay finite, then
    matrix-vector products, at the float32 precision SuperGlue's PyTorch model runs them in. log is increasing, so
    each row's best column is the argmax of kernel * v and each column's best row the argmax of kernel * u; the score
    is exp(log transport) = kernel * u * v * (M + N). A row or column that underflows falls back to log space.
    """
    import cv2

    rows, columns = couplings.shape[-2] - 1, couplings.shape[-1] - 1
    scale = rows + columns
    mu = np.full(rows + 1, 1.0 / scale, dtype=np.float32)
    mu[-1] = columns / scale
    nu = np.full(columns + 1, 1.0 / scale, dtype=np.float32)
    nu[-1] = rows / scale
    cost = np.asarray(couplings, dtype=np.float32).reshape(rows + 1, columns + 1)
    kernel = cv2.exp(cost - cost.max())
    kernel_t = np.ascontiguousarray(kernel.T)
    u, v = np.ones(rows + 1, dtype=np.float32), np.ones(columns + 1, dtype=np.float32)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for _ in range(iterations):
            u = mu / (kernel @ v)
            v = nu / (kernel_t @ u)
    if not (np.all(np.isfinite(u)) and np.all(np.isfinite(v)) and np.all(u > 0) and np.all(v > 0)):
        return extract_matches(log_sinkhorn(couplings, iterations), threshold)
    by_row = kernel[:-1, :-1] * v[None, :-1]
    best0 = by_row.argmax(1)
    best1 = (kernel_t[:-1, :-1] * u[None, :-1]).argmax(1)
    mutual = best1[best0] == np.arange(rows)
    scores = np.where(mutual, by_row[np.arange(rows), best0] * u[:-1] * scale, 0.0)
    valid = mutual & (scores > threshold)
    return np.where(valid, best0, -1), np.where(valid, scores, 0.0)


def rotate_intrinsics(K: np.ndarray, width: int, height: int, rotation: int) -> np.ndarray:
    """SuperGlue's utils.rotate_intrinsics for an image of (width, height) after the rotation."""
    w, h = (height, width) if rotation % 2 else (width, height)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if rotation == 1:
        return np.array([[fy, 0.0, cy], [0.0, fx, w - 1 - cx], [0.0, 0.0, 1.0]])
    if rotation == 2:
        return np.array([[fx, 0.0, w - 1 - cx], [0.0, fy, h - 1 - cy], [0.0, 0.0, 1.0]])
    return np.array([[fy, 0.0, h - 1 - cy], [0.0, fx, cx], [0.0, 0.0, 1.0]])


def rotate_pose_inplane(i_T_w: np.ndarray, rotation: int) -> np.ndarray:
    """SuperGlue's utils.rotate_pose_inplane, float32 rotation matrices included."""
    matrices = [
        np.array([[np.cos(r), -np.sin(r), 0.0, 0.0], [np.sin(r), np.cos(r), 0.0, 0.0],
                  [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        for r in [np.deg2rad(d) for d in (0, 270, 180, 90)]
    ]
    return np.dot(matrices[rotation], i_T_w)


def image_intrinsics(
    K: np.ndarray, original_size: Sequence[int], input_size: Sequence[int], rotation: int
) -> np.ndarray:
    """An original image's intrinsics mapped onto the resized, rotated input its keypoints refer to, as
    match_pairs.py's scale_intrinsics and rotate_intrinsics do. The image is stretched to the input size, with width
    and height swapped for an odd quarter turn, before it is rotated, so the scales stay in the original axes;
    match_pairs.py swaps them, which only its isotropic resize tolerates."""
    width, height = input_size
    resized = (height, width) if rotation % 2 else (width, height)
    sx, sy = np.asarray(original_size, dtype=np.float64) / np.array(resized, dtype=np.float64)
    K = np.diag([1 / sx, 1 / sy, 1.0]) @ K
    return rotate_intrinsics(K, width, height, rotation) if rotation else K


@dataclass(frozen=True)
class Images:
    """Every image's stored SuperPoint output, padded to KEYPOINTS, in pixels of the 640 x 480 input."""

    names: list[str]
    rotations: np.ndarray  # [images], quarter turns applied before SuperPoint
    keypoints: np.ndarray  # [images, KEYPOINTS, 2]
    scores: np.ndarray  # [images, KEYPOINTS]
    descriptors: np.ndarray  # [images, KEYPOINTS, DESCRIPTOR_SIZE]
    counts: np.ndarray  # [images], stored keypoints before padding


@dataclass(frozen=True)
class Pairs:
    """Each pair's images and its ground truth mapped onto the inputs the keypoints refer to."""

    images: np.ndarray  # [pairs, 2] indices into Images
    intrinsics: np.ndarray  # [pairs, 2, 3, 3]
    poses: np.ndarray  # [pairs, 4, 4] image 0 to image 1
    usable: np.ndarray  # [pairs], both images have KEYPOINTS keypoints


@dataclass(frozen=True)
class Dataset:
    images: Images
    pairs: Pairs


def read_pairs(directory: Path) -> list[list[str]]:
    lines = [line.split() for line in (directory / PAIRS_FILE).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != PAIRS or any(len(line) != 38 for line in lines):
        raise SystemExit(f"{PAIRS_FILE} must hold {PAIRS} pairs of 38 fields")
    return lines


def read_images(directory: Path) -> tuple[Images, np.ndarray]:
    """Every image's stored keypoints, scores and descriptors, and each image's original (width, height)."""
    names, original_sizes, rotations, counts = [], [], [], []
    keypoints, scores, descriptors = [], [], []
    for row in (directory / IMAGES_FILE).read_text(encoding="utf-8").splitlines():
        name, width, height, rotation, count = row.split()
        stem = directory / SPLIT / str(Path(name).with_suffix(""))
        arrays = {
            key: np.load(stem / f"{key}.npy", allow_pickle=False) for key in ("keypoints", "scores", "descriptors")
        }
        count = int(count)
        if arrays["keypoints"].shape != (count, 2) or arrays["descriptors"].shape != (count, DESCRIPTOR_SIZE):
            raise SystemExit(f"{name}'s keypoints do not match {IMAGES_FILE}")
        pad = KEYPOINTS - count
        names.append(name)
        original_sizes.append((int(width), int(height)))
        rotations.append(int(rotation))
        counts.append(count)
        keypoints.append(np.pad(arrays["keypoints"], ((0, pad), (0, 0))))
        scores.append(np.pad(arrays["scores"], (0, pad)))
        descriptors.append(np.pad(arrays["descriptors"], ((0, pad), (0, 0))))
    images = Images(
        names, np.array(rotations), np.array(keypoints), np.array(scores), np.array(descriptors), np.array(counts)
    )
    return images, np.array(original_sizes)


def load_dataset(directory: Path) -> Dataset:
    """Every image's stored SuperPoint keypoints, and each pair's intrinsics and pose mapped onto the resized, rotated
    inputs the keypoints refer to."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("id"), manifest.get("variant"), manifest.get("keypoints")) != ("yfcc100m-keypoints", "val",
                                                                                    KEYPOINTS):
        raise SystemExit(f"{directory} is not the {DATASET} dataset with {KEYPOINTS} keypoints per image")
    lines = read_pairs(directory)
    images, original_sizes = read_images(directory)
    position = {name: index for index, name in enumerate(images.names)}
    pair_images, intrinsics, poses = [], [], []
    for line in lines:
        if line[0] not in position or line[1] not in position:
            raise SystemExit(f"{IMAGES_FILE} has no keypoints for {line[0]} or {line[1]}")
        pair = (position[line[0]], position[line[1]])
        for image, rotation in zip(pair, (int(line[2]), int(line[3]))):
            if images.rotations[image] != rotation:
                raise SystemExit(f"{images.names[image]} was detected with rotation {images.rotations[image]}, "
                                 f"not {rotation}")
        pose = np.array(line[22:], dtype=np.float64).reshape(4, 4)
        cameras, camera_T_world = [], []
        for image, values, start in ((pair[0], line[4:13], np.eye(4)), (pair[1], line[13:22], pose)):
            rotation = int(images.rotations[image])
            K = np.array(values, dtype=np.float64).reshape(3, 3)
            cameras.append(image_intrinsics(K, original_sizes[image], (SUPERPOINT_WIDTH, SUPERPOINT_HEIGHT), rotation))
            camera_T_world.append(rotate_pose_inplane(start, rotation) if rotation else start)
        if images.rotations[pair[0]] or images.rotations[pair[1]]:
            pose = camera_T_world[1] @ np.linalg.inv(camera_T_world[0])
        pair_images.append(pair)
        intrinsics.append(cameras)
        poses.append(pose)
    pair_images = np.array(pair_images, dtype=np.int32)
    pairs = Pairs(
        pair_images,
        np.array(intrinsics, dtype=np.float64),
        np.array(poses, dtype=np.float64),
        (images.counts[pair_images] >= KEYPOINTS).all(1),
    )
    return Dataset(images, pairs)


def usable_pairs(dataset: Dataset) -> list[int]:
    """The pairs the evaluation scores: those whose images both have KEYPOINTS keypoints."""
    return [pair for pair in range(PAIRS) if dataset.pairs.usable[pair]]


def matcher_inputs(images: Images, pair_images: Sequence[int]) -> list[np.ndarray]:
    """One pair's MPK inputs, channels-last in the declared order, with keypoints normalized by the input size."""
    values = {}
    for side, image in enumerate(pair_images):
        values[f"keypoints{side}"] = normalize_keypoints(images.keypoints[image], SUPERPOINT_WIDTH, SUPERPOINT_HEIGHT)
        values[f"scores{side}"] = images.scores[image]
        values[f"descriptors{side}"] = images.descriptors[image]
    return [np.ascontiguousarray(values[name], dtype=np.float32).reshape(shape) for name, shape in INPUTS.items()]


def couplings_matrix(output: np.ndarray) -> np.ndarray:
    """The MPK's channels-last couplings as the matrix with image-0 keypoints as rows."""
    if output.shape not in OUTPUT_SHAPES:
        raise ValueError(f"unexpected MPK output: {output.shape}")
    if not np.isfinite(output).all():
        raise ValueError("MPK output contains non-finite values")
    return output.reshape(KEYPOINTS + 1, KEYPOINTS + 1)


def _normalize(points: np.ndarray, K: np.ndarray) -> np.ndarray:
    return (points - K[[0, 1], [2, 2]][None]) / K[[0, 1], [0, 1]][None]


def estimate_pose(points0: np.ndarray, points1: np.ndarray, K0: np.ndarray, K1: np.ndarray):
    """SuperGlue's utils.estimate_pose: the essential matrix by RANSAC, then the pose with the most inliers."""
    import cv2

    if len(points0) < 5:
        return None
    f_mean = np.mean([K0[0, 0], K1[1, 1], K0[0, 0], K1[1, 1]])
    points0, points1 = _normalize(points0, K0), _normalize(points1, K1)
    # RANSAC samples at random; a fixed seed makes every run score the same.
    cv2.setRNGSeed(0)
    E, mask = cv2.findEssentialMat(
        points0, points1, np.eye(3), threshold=POSE_PIXELS / f_mean, prob=RANSAC_CONFIDENCE, method=cv2.RANSAC
    )
    if E is None:
        return None
    best, pose = 0, None
    for candidate in np.split(E, len(E) / 3):
        # OpenCV 4.11-4.14 return (inliers, R, t, mask) for this call; the first three are the same in every overload.
        inliers, R, t = cv2.recoverPose(candidate, points0, points1, np.eye(3), 1e9, mask=mask)[:3]
        if inliers > best:
            best, pose = inliers, (R, t[:, 0])
    return pose


def epipolar_errors(points0: np.ndarray, points1: np.ndarray, T_0to1: np.ndarray, K0: np.ndarray,
                    K1: np.ndarray) -> np.ndarray:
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


def score_pair(couplings: np.ndarray, dataset: Dataset, pair: int) -> dict[str, float]:
    """Match one pair from its [N+1, N+1] couplings and score the matches and the pose as match_pairs.py does."""
    matches, _ = sinkhorn_matches(couplings, SINKHORN_ITERATIONS, MATCH_THRESHOLD)
    image0, image1 = dataset.pairs.images[pair]
    K0, K1 = dataset.pairs.intrinsics[pair]
    T_0to1 = dataset.pairs.poses[pair]
    valid = matches >= 0
    points0 = dataset.images.keypoints[image0][valid].astype(np.float64)
    points1 = dataset.images.keypoints[image1][matches[valid]].astype(np.float64)
    correct = epipolar_errors(points0, points1, T_0to1, K0, K1) < EPIPOLAR_THRESHOLD
    pose = estimate_pose(points0, points1, K0, K1)
    return {
        "pose_error": np.inf if pose is None else pose_error(T_0to1, *pose),
        "precision": float(correct.mean()) if len(correct) else 0.0,
        "matching_score": float(correct.sum()) / KEYPOINTS,
        "matches": float(valid.sum()),
    }


def pair_scores(dataset: Dataset, pairs: Sequence[int],
                couplings_of: Callable[[list[np.ndarray]], np.ndarray]) -> Iterator[dict[str, float]]:
    """Each pair's scores, in pair order. The matcher runs one pair at a time while the scorer threads work on the
    pairs before it."""
    with ThreadPoolExecutor(SCORERS) as scorers:
        pending: deque = deque()
        for pair in pairs:
            couplings = couplings_of(matcher_inputs(dataset.images, dataset.pairs.images[pair]))
            pending.append(scorers.submit(score_pair, couplings, dataset, pair))
            # Waiting here bounds the couplings held in memory when the scorers fall behind.
            if len(pending) > 2 * SCORERS:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def evaluate(dataset: Dataset, pairs: Sequence[int],
             couplings_of: Callable[[list[np.ndarray]], np.ndarray]) -> tuple[dict[str, float], dict[str, float]]:
    """Score the pairs with couplings_of(inputs), which returns the [N+1, N+1] couplings; return metrics and totals."""
    rows = []
    started = time.monotonic()
    for count, row in enumerate(pair_scores(dataset, pairs, couplings_of), start=1):
        rows.append(row)
        if count == 1 or count % 500 == 0 or count == len(pairs):
            log(f"{count}/{len(pairs)} pairs, {(time.monotonic() - started) / count * 1000:.0f} ms/pair")
    aucs = pose_auc([row["pose_error"] for row in rows])
    metrics = {f"pose_auc_{degrees}": auc for degrees, auc in zip(AUC_DEGREES, aucs)}
    metrics["match_precision"] = float(np.mean([row["precision"] for row in rows]))
    metrics["matching_score"] = float(np.mean([row["matching_score"] for row in rows]))
    return metrics, {"matches": round(float(np.mean([row["matches"] for row in rows])), 1)}


def parse_mpks(values: list[str]) -> Path:
    mpks = dict(value.split("=", 1) for value in values)
    if set(mpks) != {"model"}:
        raise SystemExit("--mpk must name exactly model=<path>")
    return Path(mpks["model"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many usable pairs")
    args = parser.parse_args(argv)
    dataset_id, directory = args.dataset.split("=", 1)
    if dataset_id != DATASET:
        raise SystemExit(f"--dataset must be {DATASET}, got {dataset_id}")
    dataset = load_dataset(Path(directory))
    usable = usable_pairs(dataset)
    pairs = subset.sample(usable, args.limit)

    import pyneat

    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Tensor
    # The inputs are keypoint features, not images: Neat only quantizes and tessellates them.
    options.preprocess.resize.enable = pyneat.AutoFlag.Off
    options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
    options.preprocess.normalize.enable = pyneat.AutoFlag.Off
    model = pyneat.Model(str(parse_mpks(args.mpk)), options)
    runner = None

    def couplings_of(inputs: list[np.ndarray]) -> np.ndarray:
        nonlocal runner
        tensors = [pyneat.Tensor.from_numpy(value, copy=False) for value in inputs]
        if runner is None:
            runner = model.build(tensors)
        (output,) = runner.run(tensors, timeout_ms=120000)
        # A scorer thread reads the couplings while the next pair runs, so they need their own copy.
        return couplings_matrix(output.to_numpy(copy=True))

    started = time.monotonic()
    metrics, totals = evaluate(dataset, pairs, couplings_of)
    result = {
        "metrics": metrics,
        "split": SPLIT, "evaluated_samples": len(pairs), "available_samples": len(usable),
        "details": {
            "keypoints": f"SuperPoint FP32 at {SUPERPOINT_WIDTH}x{SUPERPOINT_HEIGHT}, best {KEYPOINTS}",
            "skipped_pairs": PAIRS - len(usable), "matches_per_pair": totals["matches"],
            "seconds": round(time.monotonic() - started, 1),
        },
    }
    report = model_report.from_accuracy({DATASET: result})
    report.save(args.output)
    print(json.dumps({name: round(value, 4) for name, value in metrics.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
