r"""Benchmark SuperGlue Outdoor on one stored pair of SuperPoint features.

Core times the graph that inference.py configures, from the pair's normalized keypoints, scores and descriptors to the
couplings. The CPU's keypoint normalization, Sinkhorn iterations and mutual matching are not timed. The pair is a
repeatable choice from annotations/pairs_val.txt whose images each have 512 points.

Set up the DevKit shell as in step 7 of docs/getting-started.md, with requirements-performance.txt installed.
Run from /media/nvme/neat-tests/superglue_outdoor.

    ~/pyneat/bin/python models/superglue_outdoor/scripts/performance.py \
        --mpk build/superglue_outdoor/w8a8_mixed/model/superglue_outdoor_w8a8_mixed_mpk.tar.gz \
        --dataset yfcc100m-keypoints-val=/media/nvme/datasets/yfcc100m-keypoints-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it. For another build
profile, replace w8a8_mixed in the paths.
"""

from __future__ import annotations

import model_report
import pyneat
from inference import Features, SuperglueOutdoor
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

DATASET = "yfcc100m-keypoints-val"
IMAGES_FILE = "annotations/images.txt"
PAIRS_FILE = "annotations/pairs_val.txt"


def benchmark(
    matcher: SuperglueOutdoor, pair: tuple[str, str], features_a: Features, features_b: Features
) -> model_report.Report:
    model = matcher.model
    options = pyneat.BenchmarkOptions()
    options.num_samples = 1_000
    options.min_duration_ms = 60_000
    options.include_mla_layer_stats = True
    options.include_mla_stage_stats = True
    options.inputs = matcher.input_tensors(features_a, features_b)

    return model_report.from_performance(
        model.benchmark(options),
        {"model": model},
        workload=(
            f"{DATASET} pair {pair[0]} and {pair[1]}, {matcher.KEYPOINTS} SuperPoint keypoints per image, "
            "from prepared float32 keypoints, scores and descriptors to the float32 couplings. "
            "Not timed: SuperPoint, CPU keypoint normalization, copying the couplings to NumPy, validating them, "
            f"{matcher.SINKHORN_ITERATIONS} Sinkhorn iterations and mutual-match extraction."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, __doc__, DATASET)
    pair, features_a, features_b = load_inputs(args.dataset_dir, IMAGES_FILE, PAIRS_FILE)

    with model_package("superglue_outdoor", {"model": args.mpk}) as model_package_dir:
        with SuperglueOutdoor(model_package_dir) as matcher:
            # The class's output checks stop the stage before timing if the runner fails.
            matcher.infer(features_a, features_b)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(matcher, pair, features_a, features_b)

    report.save(args.output)


if __name__ == "__main__":
    main()
