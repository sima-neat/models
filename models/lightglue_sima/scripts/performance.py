"""Benchmark LightGlue with Neat Core on one keypoint pair and save its report.

LightGlue takes keypoints, not images. Given --dataset yfcc100m-superpoint-open-val=<extracted directory>, the benchmark
repeats one random.Random(0) val pair whose images both have 512 keypoints, the SuperPoint Open keypoints accuracy.py
matches. The CPU encodes both images' keypoints once, before the benchmark, and Core's benchmark times the Model on
those tensors. The report covers the Model only: an application also encodes each pair's keypoints and extracts the
mutual matches on the CPU, as accuracy.py does, and this benchmark leaves both out.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import numpy as np
import pyneat
from calibration import INPUT_SHAPES, KEYPOINTS, Pair, dataset_root, features, matcher_inputs, usable_pairs

TIMEOUT_MS = 10000

# One image's 512 keypoints [512, 2] in pixels of the 640x480 input and its descriptors [512, 256].
ImageFeatures = tuple[np.ndarray, np.ndarray]


def tensor_options() -> pyneat.ModelOptions:
    options = pyneat.ModelOptions()
    options.preprocess.kind = pyneat.InputKind.Tensor
    # The script encodes the keypoints; Neat only quantizes and tessellates the inputs.
    options.preprocess.resize.enable = pyneat.AutoFlag.Off
    options.preprocess.color_convert.enable = pyneat.AutoFlag.Off
    options.preprocess.normalize.enable = pyneat.AutoFlag.Off
    return options


def input_tensors(inputs: dict[str, np.ndarray]) -> list[pyneat.Tensor]:
    """The matcher's inputs as Neat tensors in EV74 memory."""
    return [pyneat.Tensor.from_numpy(inputs[name], copy=True, memory=pyneat.TensorMemory.EV74) for name in INPUT_SHAPES]


def benchmark_pair(dataset: Path) -> tuple[Pair, tuple[ImageFeatures, ImageFeatures]]:
    """One val pair whose images both have 512 keypoints, chosen with a fixed seed so every run measures the same
    input, and both images' keypoints and descriptors."""
    root = dataset_root(dataset)
    pair = random.Random(0).choice(sorted(usable_pairs(root), key=lambda item: (item.name0, item.name1)))
    return pair, (features(root, pair.name0), features(root, pair.name1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpk", required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help="yfcc100m-superpoint-open-val=<extracted directory>")
    parser.add_argument("--output", required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args()
    dataset_id, dataset_dir = args.dataset.split("=", 1)
    pair, images = benchmark_pair(Path(dataset_dir))
    tensors = input_tensors(matcher_inputs(*images))

    model = pyneat.Model(args.mpk, tensor_options())
    (assignment,) = model.run(tensors, timeout_ms=TIMEOUT_MS)
    if not np.isfinite(assignment.to_numpy(copy=False)).all():
        raise RuntimeError(f"{pair.name0} {pair.name1}: the assignment holds a NaN or infinite value")
    # Request 1000 samples and a 60 s minimum measurement duration.
    benchmark_options = pyneat.BenchmarkOptions()
    benchmark_options.num_samples = 1000
    benchmark_options.min_duration_ms = 60000
    benchmark_options.include_mla_layer_stats = True
    benchmark_options.include_mla_stage_stats = True
    benchmark_options.inputs = tensors
    report = model_report.from_performance(
        model.benchmark(benchmark_options),
        {"model": model},
        workload=(
            f"{dataset_id} pair {pair.name0} and {pair.name1}, {KEYPOINTS} SuperPoint Open keypoints per image, "
            f"encoded once before timing; the Model only, on the tensor route. Not timed: the CPU's keypoint encoding "
            f"and mutual-match extraction"
        ),
    )
    report.save(args.output)


if __name__ == "__main__":
    main()
