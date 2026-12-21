r"""Benchmark SuperGlue Outdoor's whole prediction on one stored pair of SuperPoint features.

One sample is one pair through infer(): the CPU checks and normalizes both images' stored keypoints, the MPK scores
every pairing, and the CPU runs Sinkhorn and keeps the mutual matches. The pair is a repeatable choice from
annotations/pairs_val.txt whose images each have 512 points.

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

import argparse
import random
from pathlib import Path

import numpy as np
from calibration import dataset_root
from inference import Features, SuperglueOutdoor
from model_inputs.package import model_package
from model_report import Report
from model_report.pipeline import benchmark_pipeline

DATASET = "yfcc100m-keypoints-val"
IMAGES_FILE = "annotations/images.txt"
PAIRS_FILE = "annotations/pairs_val.txt"


def _features(root: Path, name: str) -> Features:
    stem = root / "val" / Path(name).with_suffix("")

    return Features(
        np.load(stem / "keypoints.npy", allow_pickle=False),
        np.load(stem / "scores.npy", allow_pickle=False).astype(np.float32, copy=False),
        np.load(stem / "descriptors.npy", allow_pickle=False).astype(np.float32, copy=False),
        SuperglueOutdoor.IMAGE_SIZE,
    )


def load_inputs(dataset: Path) -> tuple[tuple[str, str], Features, Features]:
    """Pick a reproducible pair with 512 real keypoints in both images."""
    root = dataset_root(dataset)
    rows = (root / IMAGES_FILE).read_text(encoding="utf-8").splitlines()
    counts = {row.split()[0]: int(row.split()[4]) for row in rows}

    lines = (root / PAIRS_FILE).read_text(encoding="utf-8").splitlines()
    pairs = [tuple(line.split()[:2]) for line in lines if line.strip()]
    full = [names for names in pairs if all(counts.get(name) == SuperglueOutdoor.KEYPOINTS for name in names)]
    if not full:
        raise SystemExit(f"{PAIRS_FILE} lists no pair whose images both hold {SuperglueOutdoor.KEYPOINTS} keypoints")

    names = random.Random(0).choice(full)

    return names, _features(root, names[0]), _features(root, names[1])


def benchmark(matcher: SuperglueOutdoor, names: tuple[str, str], features_a: Features, features_b: Features) -> Report:
    return benchmark_pipeline(
        lambda: matcher.infer(features_a, features_b),
        matcher.model,
        close=matcher.close,
        workload=(
            f"the {DATASET} pair {names[0]} and {names[1]}, {matcher.KEYPOINTS} keypoints each, "
            f"keypoint normalization on the CPU, the MPK, then {matcher.SINKHORN_ITERATIONS} Sinkhorn iterations and "
            "mutual-match extraction on the CPU. "
            "Not timed: SuperPoint, whose stored keypoints, scores and descriptors are loaded before timing."
        ),
        inputs=matcher.input_tensors(features_a, features_b),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help=f"{DATASET}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    args = parser.parse_args(argv)

    dataset_id, _, dataset_dir = args.dataset.partition("=")
    if dataset_id != DATASET or not dataset_dir:
        parser.error(f"--dataset must be {DATASET}=<extracted directory>, got {args.dataset}")

    names, features_a, features_b = load_inputs(Path(dataset_dir))

    with (
        model_package("superglue_outdoor", {"model": args.mpk}) as model_package_dir,
        SuperglueOutdoor(model_package_dir) as matcher,
    ):
        # The class's output checks stop the stage before timing if the runner fails.
        matcher.infer(features_a, features_b)

        report = benchmark(matcher, names, features_a, features_b)

    report.save(args.output)


if __name__ == "__main__":
    main()
