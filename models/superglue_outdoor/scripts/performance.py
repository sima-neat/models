"""Benchmark SuperGlue with Neat Core on one keypoint pair and save its report.

SuperGlue takes keypoints, not images. Given --dataset yfcc100m-keypoints-val=<extracted directory>, the benchmark
repeats one random.Random(0) pair of annotations/pairs_val.txt whose images both hold 512 keypoints, the SuperPoint
FP32 keypoints accuracy.py matches. The CPU normalizes both images' keypoints once, before the benchmark, and Core's
benchmark times the Model on the pair's tensors. The report covers the Model only: the upstream model ends with 20
Sinkhorn iterations and the mutual-match extraction, which an application runs on the CPU, as accuracy.py does, and
this benchmark leaves both out.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from calibration import DESCRIPTOR_SIZE, INPUT_SHAPES, KEYPOINTS, dataset_root, normalized

DATASET = "yfcc100m-keypoints-val"
IMAGES_FILE = "annotations/images.txt"
PAIRS_FILE = "annotations/pairs_val.txt"


def dataset_pair(dataset: Path) -> tuple[tuple[str, str], list[np.ndarray]]:
    """One random.Random(0) pair of pairs_val.txt whose images both hold 512 stored keypoints, and its inputs in the
    MPK's order: each image's normalized keypoints, scores and descriptors, channels-last."""
    root = dataset_root(dataset)
    rows = (root / IMAGES_FILE).read_text(encoding="utf-8").splitlines()
    counts = {row.split()[0]: int(row.split()[4]) for row in rows}
    lines = (root / PAIRS_FILE).read_text(encoding="utf-8").splitlines()
    pairs = [tuple(line.split()[:2]) for line in lines if line.strip()]
    full = [names for names in pairs if all(counts.get(name) == KEYPOINTS for name in names)]
    if not full:
        raise SystemExit(f"{PAIRS_FILE} lists no pair whose images both hold {KEYPOINTS} keypoints")
    names = random.Random(0).choice(full)
    values = []
    for name in names:
        stem = root / "val" / str(Path(name).with_suffix(""))
        keypoints, scores, descriptors = (
            np.load(stem / f"{key}.npy", allow_pickle=False) for key in ("keypoints", "scores", "descriptors")
        )
        values += [normalized(keypoints), scores.reshape(KEYPOINTS, 1), descriptors.reshape(KEYPOINTS, DESCRIPTOR_SIZE)]
    shapes = INPUT_SHAPES.values()
    return names, [np.ascontiguousarray(value, np.float32).reshape(shape) for value, shape in zip(values, shapes)]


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
    names, inputs = dataset_pair(Path(dataset_dir))

    model = pyneat.Model(args.mpk, tensor_options())
    # Request 1000 samples and a 60 s minimum measurement duration.
    benchmark_options = pyneat.BenchmarkOptions()
    benchmark_options.num_samples = 1000
    benchmark_options.min_duration_ms = 60000
    benchmark_options.include_mla_layer_stats = True
    benchmark_options.include_mla_stage_stats = True
    benchmark_options.inputs = [pyneat.Tensor.from_numpy(value, copy=True) for value in inputs]
    report = model_report.from_performance(
        model.benchmark(benchmark_options),
        {"model": model},
        workload=(
            f"the {dataset_id} pair {names[0]} and {names[1]}, {KEYPOINTS} keypoints each, normalized once before "
            f"timing; the Model only, on the tensor route. Not timed: the CPU's 20 Sinkhorn iterations and "
            f"mutual-match extraction"
        ),
    )
    report.save(args.output)


if __name__ == "__main__":
    main()
