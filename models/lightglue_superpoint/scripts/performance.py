r"""Benchmark LightGlue SuperPoint on one prepared pair from yfcc100m-keypoints val.

Core times the graph that inference.py configures, from the pair's encoded keypoints and descriptors to the assignment
scores. The CPU's keypoint encoding and mutual matching are not timed.

Set up the DevKit shell as in step 7 of docs/getting-started.md. Run from /media/nvme/neat-tests/lightglue_superpoint.

    ~/pyneat/bin/python models/lightglue_superpoint/scripts/performance.py \
        --mpk build/lightglue_superpoint/w8a8_mixed/model/lightglue_superpoint_w8a8_mixed_mpk.tar.gz \
        --dataset yfcc100m-keypoints-val=/media/nvme/datasets/yfcc100m-keypoints-val \
        --output results/performance

It writes results/performance/model-report.json, with Core's benchmark-report.json beside it. For another build
profile, replace w8a8_mixed in the paths.
"""

from __future__ import annotations

import model_report
import pyneat
from calibration import Pair
from inference import Features, LightglueSuperpoint
from model_inputs.package import model_package
from utils.performance_helpers import load_inputs, parse_args

DATASET = "yfcc100m-keypoints-val"


def benchmark(
    matcher: LightglueSuperpoint, pair: Pair, features_a: Features, features_b: Features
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
            f"{DATASET} pair {pair.name0} and {pair.name1}, {matcher.KEYPOINTS} SuperPoint keypoints per image, "
            "from prepared float32 keypoint encodings and descriptors to the float32 assignment scores. "
            "Not timed: SuperPoint, CPU keypoint encoding, copying the scores to NumPy, validating them and "
            "mutual-match extraction."
        ),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, __doc__, DATASET)
    pair, features_a, features_b = load_inputs(args.dataset_dir, LightglueSuperpoint.KEYPOINTS)

    with model_package("lightglue_superpoint", {"model": args.mpk}) as model_package_dir:
        with LightglueSuperpoint(model_package_dir) as matcher:
            # The class's output checks stop the stage before timing if the runner fails.
            matcher.infer(features_a, features_b)

        # The runner is closed. Core can benchmark the model while its package is still available.
        report = benchmark(matcher, pair, features_a, features_b)

    report.save(args.output)


if __name__ == "__main__":
    main()
