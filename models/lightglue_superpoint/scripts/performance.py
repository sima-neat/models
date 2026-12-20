r"""Benchmark LightGlue SuperPoint on one prepared pair from yfcc100m-keypoints val.

Core times the model alone on the pair's encoded inputs.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/lightglue_superpoint.

    ~/pyneat/bin/python models/lightglue_superpoint/scripts/performance.py \
        --mpk build/lightglue_superpoint/w8a8_mixed/model/lightglue_superpoint_w8a8_mixed_mpk.tar.gz \
        --dataset yfcc100m-keypoints-val=/media/nvme/datasets/yfcc100m-keypoints-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it. For another build
profile, replace w8a8_mixed in the paths.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import model_report
import pyneat
from calibration import IMAGE_HEIGHT, IMAGE_WIDTH, Pair, dataset_root, features, usable_pairs
from inference import Features, LightglueSuperpoint
from model_inputs.package import model_package

DATASET = "yfcc100m-keypoints-val"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    dataset_id, _, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not dataset_dir:
        parser.error(f"--dataset must be {DATASET}=<extracted directory>, got {args.dataset}")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path) -> tuple[Pair, Features, Features]:
    """Pick a reproducible pair with 512 real keypoints in both images."""
    root = dataset_root(dataset)
    pairs = sorted(usable_pairs(root), key=lambda item: (item.name0, item.name1))
    if not pairs:
        raise SystemExit(f"{root} has no pairs with {LightglueSuperpoint.KEYPOINTS} keypoints per image")

    pair = random.Random(0).choice(pairs)
    features_a = Features(*features(root, pair.name0), image_size=(IMAGE_WIDTH, IMAGE_HEIGHT))
    features_b = Features(*features(root, pair.name1), image_size=(IMAGE_WIDTH, IMAGE_HEIGHT))

    return pair, features_a, features_b


def benchmark(
    matcher: LightglueSuperpoint, pair: Pair, features_a: Features, features_b: Features
) -> model_report.Report:
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = matcher.input_tensors(features_a, features_b)

    return model_report.from_performance(
        matcher.model.benchmark(options),
        {"model": matcher.model},
        workload=(
            f"{DATASET} pair {pair.name0} and {pair.name1}, {matcher.KEYPOINTS} SuperPoint keypoints per image. "
            "Core measures the Model only, on the tensor route. "
            "Not timed: SuperPoint, CPU keypoint encoding and mutual-match extraction."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    pair, features_a, features_b = load_inputs(args.dataset_dir)

    with model_package("lightglue_superpoint", {"model": args.mpk}) as model_package_dir:
        with LightglueSuperpoint(model_package_dir) as matcher:
            matcher.infer(features_a, features_b)

        report = benchmark(matcher, pair, features_a, features_b)

    report.save(args.output)


if __name__ == "__main__":
    main()
