"""Benchmark a compiled LightGlue SuperPoint MPK on a prepared feature pair from yfcc100m-keypoints val.

See docs/getting-started.md for DevKit setup and commands.
"""

from __future__ import annotations

import model_report
import pyneat
from calibration import Pair
from inference import Features, LightglueSuperpoint
from model_inputs.package import model_package
from model_report.performance import parse_performance_args
from utils.performance_helpers import load_inputs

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
    args = parse_performance_args(__doc__, argv)
    if args.dataset_id != DATASET:
        raise SystemExit(f"--dataset must be {DATASET}=<extracted directory>, got {args.dataset}")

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
