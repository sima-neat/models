"""Provide accuracy.py with dataset/pair parsing, intrinsics mapping, CLI parsing, worker scoring and report saving.

baseline_accuracy.py loads this module through accuracy.py on a host, so it imports no PyNeat.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import model_report
import numpy as np
from model_report import log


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
        np.array(
            [
                [np.cos(r), -np.sin(r), 0.0, 0.0],
                [np.sin(r), np.cos(r), 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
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


def read_pairs(directory: Path, pairs_file: str, expected_pairs: int) -> list[list[str]]:
    lines = [line.split() for line in (directory / pairs_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != expected_pairs or any(len(line) != 38 for line in lines):
        raise SystemExit(f"{pairs_file} must hold {expected_pairs} pairs of 38 fields")

    return lines


def read_images(
    directory: Path, images_file: str, split: str, keypoints_count: int, descriptor_size: int
) -> tuple[Images, np.ndarray]:
    """Every image's stored keypoints, scores and descriptors, and each image's original (width, height)."""
    names, original_sizes, rotations, counts = [], [], [], []
    keypoints, scores, descriptors = [], [], []
    for row in (directory / images_file).read_text(encoding="utf-8").splitlines():
        name, width, height, rotation, count_text = row.split()
        stem = directory / split / str(Path(name).with_suffix(""))
        arrays = {
            key: np.load(stem / f"{key}.npy", allow_pickle=False) for key in ("keypoints", "scores", "descriptors")
        }

        count = int(count_text)
        if (
            not 0 <= count <= keypoints_count
            or arrays["keypoints"].shape != (count, 2)
            or arrays["scores"].shape != (count,)
            or arrays["descriptors"].shape != (count, descriptor_size)
        ):
            raise SystemExit(f"{name}'s keypoints do not match {images_file}")

        names.append(name)
        original_sizes.append((int(width), int(height)))
        rotations.append(int(rotation))
        counts.append(count)

        pad = keypoints_count - count
        keypoints.append(np.pad(arrays["keypoints"], ((0, pad), (0, 0))))
        scores.append(np.pad(arrays["scores"], (0, pad)))
        descriptors.append(np.pad(arrays["descriptors"], ((0, pad), (0, 0))))

    images = Images(
        names, np.array(rotations), np.array(keypoints), np.array(scores), np.array(descriptors), np.array(counts)
    )

    return images, np.array(original_sizes)


def parse_pair_ground_truth(
    lines: list[list[str]],
    images: Images,
    original_sizes: np.ndarray,
    input_size: Sequence[int],
    images_file: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve pair image indices and map each pair's intrinsics and relative pose onto the input frames."""
    position = {name: index for index, name in enumerate(images.names)}

    pair_images, intrinsics, poses = [], [], []
    for line in lines:
        if line[0] not in position or line[1] not in position:
            raise SystemExit(f"{images_file} has no keypoints for {line[0]} or {line[1]}")

        pair = (position[line[0]], position[line[1]])
        for image, rotation in zip(pair, (int(line[2]), int(line[3]))):
            if images.rotations[image] != rotation:
                raise SystemExit(
                    f"{images.names[image]} was detected with rotation {images.rotations[image]}, not {rotation}"
                )

        pose = np.array(line[22:], dtype=np.float64).reshape(4, 4)
        cameras, camera_T_world = [], []
        for image, values, start in ((pair[0], line[4:13], np.eye(4)), (pair[1], line[13:22], pose)):
            rotation = int(images.rotations[image])
            K = np.array(values, dtype=np.float64).reshape(3, 3)
            cameras.append(image_intrinsics(K, original_sizes[image], input_size, rotation))
            camera_T_world.append(rotate_pose_inplane(start, rotation) if rotation else start)

        if images.rotations[pair[0]] or images.rotations[pair[1]]:
            pose = camera_T_world[1] @ np.linalg.inv(camera_T_world[0])

        pair_images.append(pair)
        intrinsics.append(cameras)
        poses.append(pose)

    return (
        np.array(pair_images, dtype=np.int32),
        np.array(intrinsics, dtype=np.float64),
        np.array(poses, dtype=np.float64),
    )


def scored(score: Callable, items: Iterable[tuple], workers: int) -> Iterator:
    """Yield score(*item) in item order. Worker threads score earlier items while the caller produces the next one."""
    with ThreadPoolExecutor(workers) as scorers:
        pending = deque()
        for item in items:
            pending.append(scorers.submit(score, *item))

            # Bound the number of items held in memory when the scorers fall behind.
            if len(pending) > 2 * workers:
                yield pending.popleft().result()

        while pending:
            yield pending.popleft().result()


def log_progress(count: int, total: int, started: float) -> None:
    if count == 1 or count % 500 == 0 or count == total:
        ms_per_pair = (time.monotonic() - started) * 1_000 / count
        log(f"{count}/{total} pairs, {ms_per_pair:.0f} ms/pair")


def parse_args(argv: list[str] | None, description: str, dataset: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", action="append", required=True, help="model=<path>")
    parser.add_argument("--dataset", required=True, help=f"{dataset}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--limit", type=int, help="score a seeded sample of this many usable pairs")
    args = parser.parse_args(argv)

    args.dataset_id, _, directory = args.dataset.partition("=")
    if args.dataset_id != dataset or not directory:
        parser.error(f"--dataset must be {dataset}=<extracted directory>, got {args.dataset}")

    args.dataset_dir = Path(directory)

    return args


def parse_mpks(values: list[str]) -> Path:
    if len(values) != 1 or not values[0].startswith("model=") or values[0] == "model=":
        raise SystemExit("--mpk must name exactly model=<path>")

    return Path(values[0].removeprefix("model="))


def save_report(
    args: argparse.Namespace,
    metrics: dict[str, float],
    *,
    split: str,
    evaluated_samples: int,
    available_samples: int,
    details: dict,
) -> None:
    """Save model-report.json and print the rounded metrics as the last line on stdout."""
    report = model_report.from_accuracy(
        {
            args.dataset_id: {
                "metrics": metrics,
                "split": split,
                "evaluated_samples": evaluated_samples,
                "available_samples": available_samples,
                "details": details,
            }
        }
    )
    report.save(args.output)

    print(json.dumps({name: round(value, 4) for name, value in metrics.items()}))
