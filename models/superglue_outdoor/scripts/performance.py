"""Benchmark SuperGlue with Neat Core on one keypoint pair and save its report.

SuperGlue takes keypoints, not images. Given --dataset yfcc100m-keypoints-val=<extracted directory>, the benchmark
repeats one random.Random(0) pair of annotations/pairs_val.txt whose images both hold 512 keypoints, the SuperPoint
FP32 keypoints accuracy.py matches. Core's benchmark times the Model on the pair's tensors. The report covers the Model
only: SuperGlue's own model ends with 20 Sinkhorn iterations and the mutual-match extraction, which an application
runs on the CPU, as accuracy.py does, and this benchmark leaves both out.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path

import model_report
import numpy as np
import pyneat

DATASET = "yfcc100m-keypoints-val"
IMAGES_FILE = "annotations/images.txt"
PAIRS_FILE = "annotations/pairs_val.txt"
KEYPOINTS, DESCRIPTOR_SIZE = 512, 256
# The MPK's channels-last inputs, in its order.
INPUTS = ("keypoints0", "scores0", "descriptors0", "keypoints1", "scores1", "descriptors1")
# SuperPoint's input size, which the keypoints' pixel coordinates refer to.
INPUT_WIDTH, INPUT_HEIGHT = 640, 480


@dataclass(frozen=True)
class ImageKeypoints:
    """One image's SuperPoint output, in pixels of the 640 x 480 input."""

    keypoints: np.ndarray  # [KEYPOINTS, 2]
    scores: np.ndarray  # [KEYPOINTS]
    descriptors: np.ndarray  # [KEYPOINTS, DESCRIPTOR_SIZE]


def dataset_pair(dataset: Path) -> tuple[str, list[ImageKeypoints]]:
    """One random.Random(0) pair of pairs_val.txt whose images both hold 512 stored keypoints, with its name."""
    counts = {
        row.split()[0]: int(row.split()[4]) for row in (dataset / IMAGES_FILE).read_text(encoding="utf-8").splitlines()
    }
    lines = (dataset / PAIRS_FILE).read_text(encoding="utf-8").splitlines()
    pairs = [line.split()[:2] for line in lines if line.strip()]
    full = [names for names in pairs if all(counts.get(name) == KEYPOINTS for name in names)]
    if not full:
        raise SystemExit(f"{PAIRS_FILE} lists no pair whose images both hold {KEYPOINTS} keypoints")
    names = random.Random(0).choice(full)
    images = []
    for name in names:
        stem = dataset / "val" / str(Path(name).with_suffix(""))
        arrays = [np.load(stem / f"{key}.npy", allow_pickle=False) for key in ("keypoints", "scores", "descriptors")]
        images.append(ImageKeypoints(*arrays))
    return f"the {DATASET} pair {names[0]} and {names[1]}", images


def normalize_keypoints(keypoints: np.ndarray, width: int, height: int) -> np.ndarray:
    """Map pixel (x, y) keypoints to SuperGlue's frame: centred on the image, divided by 0.7 times its longer side."""
    size = np.array([width, height], dtype=np.float64)
    return ((np.asarray(keypoints, dtype=np.float64) - size / 2) / (size.max() * 0.7)).astype(np.float32)


def pair_tensors(images: list[ImageKeypoints]) -> list[np.ndarray]:
    """The pair as the MPK's channels-last inputs, each image's keypoints normalized by the input size."""
    values = {}
    for side, image in enumerate(images):
        keypoints = normalize_keypoints(image.keypoints, INPUT_WIDTH, INPUT_HEIGHT)
        values[f"keypoints{side}"] = keypoints.reshape(1, 1, KEYPOINTS, 2)
        values[f"scores{side}"] = np.asarray(image.scores, np.float32).reshape(1, 1, KEYPOINTS, 1)
        descriptors = np.asarray(image.descriptors, np.float32)
        values[f"descriptors{side}"] = descriptors.reshape(1, 1, KEYPOINTS, DESCRIPTOR_SIZE)
    return [np.ascontiguousarray(values[name]) for name in INPUTS]


def tensor_options() -> pyneat.ModelOptions:
    """The inputs are keypoint features, not images: Neat only quantizes and tessellates them."""
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Tensor
    options.preprocess.resize.enable = pyneat.AutoFlag.Off
    options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
    options.preprocess.normalize.enable = pyneat.AutoFlag.Off
    return options


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", required=True, help="directory for model-report.json")
    args = parser.parse_args()
    dataset_id, dataset_dir = args.dataset.split("=", 1)
    if dataset_id != DATASET:
        raise SystemExit(f"--dataset must be {DATASET}, got {dataset_id}")
    workload, images = dataset_pair(Path(dataset_dir))

    model = pyneat.Model(args.mpk, tensor_options())
    # Request 1000 samples and a 60 s minimum measurement duration.
    benchmark_options = pyneat.BenchmarkOptions()
    benchmark_options.num_samples = 1000
    benchmark_options.min_duration_ms = 60000
    benchmark_options.include_mla_layer_stats = True
    benchmark_options.include_mla_stage_stats = True
    benchmark_options.inputs = [pyneat.Tensor.from_numpy(value, copy=True) for value in pair_tensors(images)]
    report = model_report.from_performance(
        model.benchmark(benchmark_options),
        {"model": model},
        workload=(
            f"{workload}, {KEYPOINTS} keypoints each; the Model only, on the tensor route. Not timed: the CPU's "
            f"Sinkhorn iterations and mutual-match extraction"
        ),
    )
    report.save(args.output)


if __name__ == "__main__":
    main()
