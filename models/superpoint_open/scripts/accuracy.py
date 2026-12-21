r"""Measure SuperPoint Open's keypoint repeatability and homography accuracy with its MPK on a Modalix board.

Run from /media/nvme/neat-tests/superpoint_open on a DevKit set up as in step 8 of docs/getting-started.md.

    ~/pyneat/bin/python models/superpoint_open/scripts/accuracy.py \
        --mpk model=build/superpoint_open/w8a8/model/superpoint_open_w8a8_mpk.tar.gz \
        --dataset hpatches-val=/media/nvme/datasets/hpatches-val \
        --output results/accuracy

It writes results/accuracy/model-report.json. Add --limit 10 for a quick trial on a seeded subset.

The HPatches evaluation (arXiv:1704.05939) pairs image 1 with images 2 to 6 using homographies H_1_k. This package
differs from the paper's Table 4 protocol. It uses 106 validation sequences, stretches each image to 640x480 without
preserving aspect ratio and rescales the homography. Neat's SuperPoint decoder uses the Magic Leap demo settings and
keeps up to 1000 keypoints per image.

Following SuperPoint (arXiv:1712.07629), repeatability counts projected keypoints with a neighbour within 3 pixels.
For each reference descriptor, matching is one-way to the nearest target descriptor. OpenCV estimates a homography
from those matches with RANSAC. A homography is correct if the projected image corners are within 3 pixels of the
ground truth on average. Both metrics are means over the scored pairs.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import model_report
import numpy as np
from keypoints import HEIGHT, WIDTH, decode_image
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log

# Host scoring can load without the DevKit runtime.
try:
    from inference import SuperpointOpen
except ModuleNotFoundError as error:
    if error.name != "pyneat" or __name__ == "__main__":
        raise

SPLIT = "val"
SEQUENCES = 106
TARGETS = range(2, 7)
PIXEL_TOLERANCE = 3.0
MIN_HOMOGRAPHY_MATCHES = 4
METRICS = ("keypoint_repeatability", "homography_accuracy")
# Decode the next RGB sequences while the model runs.
WORKERS = 4
PREFETCH = 8
# Score each pair on one CPU thread while the next image runs, with at most one sequence's pairs waiting.
SCORERS = 1
PENDING_PAIRS = len(TARGETS)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help="hpatches-val=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many sequences")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    if "=" not in args.dataset:
        parser.error("--dataset must be <id>=<extracted directory>")

    args.dataset_id, dataset_dir = args.dataset.split("=", 1)
    args.dataset_dir = Path(dataset_dir)

    return args


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def load_dataset(dataset: Path, limit: int | None) -> list[Path]:
    sequences = sorted(path for path in (dataset / SPLIT).iterdir() if path.is_dir())
    if len(sequences) != SEQUENCES:
        raise SystemExit(f"expected {SEQUENCES} {SPLIT} sequences in {dataset}, found {len(sequences)}")

    return subset.sample(sequences, limit)


def prefetched(load: Callable, items: Sequence) -> Iterator:
    """Yield load(item) in order, keeping at most PREFETCH items in flight and dropping queued loads on early exit."""
    pool = ThreadPoolExecutor(WORKERS)

    try:
        pending = deque(pool.submit(load, item) for item in items[:PREFETCH])

        for item in items[PREFETCH:]:
            yield pending.popleft().result()
            pending.append(pool.submit(load, item))

        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(cancel_futures=True)


def load_sequence(directory: Path) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Original RGB frames and their homographies from image 1, scaled to the model grid."""

    def image_and_scale(index: int) -> tuple[np.ndarray, np.ndarray]:
        image = decode_image((directory / f"{index}.ppm").read_bytes())
        height, width = image.shape[:2]

        return image, np.diag([WIDTH / width, HEIGHT / height, 1.0])

    reference, reference_scale = image_and_scale(1)
    targets = []

    for index in TARGETS:
        target, scale = image_and_scale(index)
        matrix = np.loadtxt(directory / f"H_1_{index}")
        targets.append((target, scale @ matrix @ np.linalg.inv(reference_scale)))

    return reference, targets


def predict(extractor: SuperpointOpen, sequences: list[Path]) -> tuple[dict[str, float], float, float]:
    """Score each sequence as it arrives, timing loading, prediction and pair scoring together."""

    # One image at a time through infer(): a push/pull loop would copy its decoding and result checks here.
    def features_of(frame_rgb: np.ndarray) -> tuple:
        features = extractor.infer(frame_rgb)

        return features.keypoints, features.scores, features.descriptors

    started = time.monotonic()
    with contextlib.closing(prefetched(load_sequence, sequences)) as frames:
        metrics, keypoints = evaluate(frames, len(sequences), features_of)
    seconds = time.monotonic() - started

    return metrics, keypoints, seconds


def project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    projected = np.hstack([points, np.ones((len(points), 1))]) @ matrix.T

    return projected[:, :2] / projected[:, 2:]


def _inside(points: np.ndarray) -> np.ndarray:
    return (points[:, 0] >= 0) & (points[:, 0] <= WIDTH - 1) & (points[:, 1] >= 0) & (points[:, 1] <= HEIGHT - 1)


def repeatability(keypoints0: np.ndarray, keypoints1: np.ndarray, matrix: np.ndarray) -> float:
    """Share of the keypoints both images can see that have a keypoint of the other image within the tolerance."""
    projected0 = project(keypoints0, matrix)
    projected1 = project(keypoints1, np.linalg.inv(matrix))
    seen0, seen1 = projected0[_inside(projected0)], keypoints1[_inside(projected1)]

    if not len(seen0) or not len(seen1):
        return 0.0

    distances = np.linalg.norm(seen0[:, None] - seen1[None], axis=2)
    repeated = (distances.min(1) <= PIXEL_TOLERANCE).sum() + (distances.min(0) <= PIXEL_TOLERANCE).sum()

    return float(repeated / (len(seen0) + len(seen1)))


def homography_correct(points0: np.ndarray, points1: np.ndarray, matrix: np.ndarray) -> bool:
    """Estimate the homography from matched points with OpenCV's RANSAC and check where it puts the image corners."""
    if len(points0) < MIN_HOMOGRAPHY_MATCHES:
        return False

    # RANSAC samples at random; a fixed seed makes every run score the same.
    cv2.setRNGSeed(0)
    estimate, _ = cv2.findHomography(points0.astype(np.float64), points1.astype(np.float64), cv2.RANSAC)
    if estimate is None:
        return False

    corners = np.array([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1], [0, HEIGHT - 1]], dtype=np.float64)
    error = np.linalg.norm(project(corners, estimate) - project(corners, matrix), axis=1).mean()

    return bool(error <= PIXEL_TOLERANCE)


def score_pair(features0: tuple, features1: tuple, matrix: np.ndarray) -> dict[str, float]:
    """Score the decoded features of one pair against its homography."""
    keypoints0, _, descriptors0 = features0
    keypoints1, _, descriptors1 = features1

    if len(keypoints1):
        nearest = (descriptors0 @ descriptors1.T).argmax(1)
        correct = homography_correct(keypoints0, keypoints1[nearest], matrix)
    else:
        correct = False

    return {
        "keypoint_repeatability": repeatability(keypoints0, keypoints1, matrix),
        "homography_accuracy": float(correct),
        "keypoints": (len(keypoints0) + len(keypoints1)) / 2,
    }


def evaluate(sequences: Iterator, count: int, features_of: Callable[[np.ndarray], tuple]) -> tuple[dict, float]:
    """Score `count` sequences from load_sequence() with features_of(image) -> decoded features.

    Images run one at a time on the calling thread. Each pair is scored on a CPU thread while the next image runs,
    and the rows keep pair order. Returns the mean metrics over every pair and the mean keypoint count per image.
    """
    rows = []
    pending = deque()
    scorer = ThreadPoolExecutor(SCORERS)
    started = time.monotonic()

    try:
        for index, (reference, targets) in enumerate(sequences, start=1):
            features0 = features_of(reference)

            for target, matrix in targets:
                features1 = features_of(target)

                if len(pending) == PENDING_PAIRS:
                    rows.append(pending.popleft().result())
                pending.append(scorer.submit(score_pair, features0, features1, matrix))

            if index == 1 or index % 25 == 0 or index == count:
                seconds_per_sequence = (time.monotonic() - started) / index
                log(f"{index}/{count} sequences, {seconds_per_sequence:.1f} s/sequence")

        rows.extend(future.result() for future in pending)
    finally:
        scorer.shutdown(cancel_futures=True)

    if not any(row["keypoints"] for row in rows):
        raise SystemExit("no keypoints detected on the sampled HPatches sequences")

    metrics = {name: float(np.mean([row[name] for row in rows])) for name in METRICS}
    keypoints = float(np.mean([row["keypoints"] for row in rows]))

    return metrics, round(keypoints, 1)


def save_report(args: argparse.Namespace, metrics: dict, sequences: int, keypoints: float, seconds: float) -> None:
    result = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": metrics,
                "split": SPLIT,
                "evaluated_samples": sequences * len(TARGETS),
                "available_samples": SEQUENCES * len(TARGETS),
                "details": {"keypoints_per_image": keypoints, "inference_seconds": round(seconds, 1)},
            },
        }
    )
    result.save(args.output)

    measured = result.document["datasets"][args.dataset_id]["metrics"]
    print(json.dumps({name: round(value, 4) for name, value in measured.items()}))


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mpk = parse_mpks(args.mpk)
    sequences = load_dataset(args.dataset_dir, args.limit)

    with (
        model_package("superpoint_open", {"model": mpk}) as model_package_dir,
        SuperpointOpen(
            model_package_dir,
            max_frame_width=SuperpointOpen.MAX_SOURCE_SIDE,
            max_frame_height=SuperpointOpen.MAX_SOURCE_SIDE,
        ) as extractor,
    ):
        metrics, keypoints, seconds = predict(extractor, sequences)

    save_report(args, metrics, len(sequences), keypoints, seconds)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
