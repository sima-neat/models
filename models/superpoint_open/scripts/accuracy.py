"""Score SuperPoint Open's keypoint repeatability and homography accuracy on HPatches val on a DevKit.

See docs/getting-started.md for DevKit setup. Evaluates 106 HPatches val sequences (image 1 vs images 2..6 stretched
to 640x480 with rescaled homographies, Magic Leap demo decoder up to 1,000 keypoints) using 3 px repeatability and
OpenCV RANSAC homography corner accuracy (arXiv:1704.05939, arXiv:1712.07629).
"""

from __future__ import annotations

import contextlib
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from keypoints import HEIGHT, WIDTH
from model_inputs import subset
from model_inputs.package import model_package
from model_report import log
from model_report.accuracy import parse_accuracy_args, parse_mpk, prefetched, save_accuracy_report
from utils.accuracy_helpers import load_sequence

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
# Score each pair on one CPU thread while the next image runs, with at most one sequence's pairs waiting.
SCORERS = 1
PENDING_PAIRS = len(TARGETS)


def load_dataset(dataset: Path, limit: int | None) -> list[Path]:
    sequences = sorted(path for path in (dataset / SPLIT).iterdir() if path.is_dir())
    if len(sequences) != SEQUENCES:
        raise SystemExit(f"expected {SEQUENCES} {SPLIT} sequences in {dataset}, found {len(sequences)}")

    return subset.sample(sequences, limit)


def predict(extractor: SuperpointOpen, sequences: list[Path]) -> tuple[dict[str, float], float, float]:
    # One image at a time through infer(): a push/pull loop would copy its decoding and result checks here.
    def features_of(frame_rgb: np.ndarray) -> tuple:
        features = extractor.infer(frame_rgb)

        return features.keypoints, features.scores, features.descriptors

    started = time.monotonic()
    with contextlib.closing(prefetched(lambda directory: load_sequence(directory, TARGETS), sequences)) as frames:
        metrics, keypoints = evaluate(frames, len(sequences), features_of)
    seconds = time.monotonic() - started

    return metrics, keypoints, seconds


def project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    projected = np.hstack([points, np.ones((len(points), 1))]) @ matrix.T

    return projected[:, :2] / projected[:, 2:]


def _inside(points: np.ndarray) -> np.ndarray:
    return (points[:, 0] >= 0) & (points[:, 0] <= WIDTH - 1) & (points[:, 1] >= 0) & (points[:, 1] <= HEIGHT - 1)


def repeatability(keypoints0: np.ndarray, keypoints1: np.ndarray, matrix: np.ndarray) -> float:
    projected0 = project(keypoints0, matrix)
    projected1 = project(keypoints1, np.linalg.inv(matrix))
    seen0, seen1 = projected0[_inside(projected0)], keypoints1[_inside(projected1)]

    if not len(seen0) or not len(seen1):
        return 0.0

    distances = np.linalg.norm(seen0[:, None] - seen1[None], axis=2)
    repeated = (distances.min(1) <= PIXEL_TOLERANCE).sum() + (distances.min(0) <= PIXEL_TOLERANCE).sum()

    return float(repeated / (len(seen0) + len(seen1)))


def homography_correct(points0: np.ndarray, points1: np.ndarray, matrix: np.ndarray) -> bool:
    if len(points0) < MIN_HOMOGRAPHY_MATCHES:
        return False

    # RANSAC samples at random, so a fixed seed makes every run score the same.
    cv2.setRNGSeed(0)
    estimate, _ = cv2.findHomography(points0.astype(np.float64), points1.astype(np.float64), cv2.RANSAC)
    if estimate is None:
        return False

    corners = np.array([[0, 0], [WIDTH - 1, 0], [WIDTH - 1, HEIGHT - 1], [0, HEIGHT - 1]], dtype=np.float64)
    error = np.linalg.norm(project(corners, estimate) - project(corners, matrix), axis=1).mean()

    return bool(error <= PIXEL_TOLERANCE)


def score_pair(features0: tuple, features1: tuple, matrix: np.ndarray) -> dict[str, float]:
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


def main(argv: list[str] | None = None) -> int:
    args = parse_accuracy_args(__doc__, argv)
    mpk = parse_mpk(args.mpk)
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

    save_accuracy_report(
        args.output,
        args.dataset_id,
        metrics,
        split=SPLIT,
        evaluated_samples=len(sequences) * len(TARGETS),
        available_samples=SEQUENCES * len(TARGETS),
        details={"keypoints_per_image": keypoints, "inference_seconds": round(seconds, 1)},
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
