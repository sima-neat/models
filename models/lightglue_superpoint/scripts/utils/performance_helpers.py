"""LightGlue SuperPoint's performance support: CLI parsing and reproducible feature-pair loading."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from calibration import IMAGE_HEIGHT, IMAGE_WIDTH, Pair, dataset_root, features, usable_pairs
from inference import Features


def parse_args(argv: list[str] | None, description: str, dataset: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mpk", type=Path, required=True, help="compiled model archive")
    parser.add_argument("--dataset", required=True, help=f"{dataset}=<extracted directory>")
    parser.add_argument("--output", type=Path, required=True, help="directory for model-report.json")
    parser.add_argument("--resources", help="directory holding the package's licenses folder (unused)")
    args = parser.parse_args(argv)

    dataset_id, _, dataset_dir = args.dataset.partition("=")
    if dataset_id != dataset or not dataset_dir:
        parser.error(f"--dataset must be {dataset}=<extracted directory>, got {args.dataset}")

    args.dataset_dir = Path(dataset_dir)

    return args


def load_inputs(dataset: Path, keypoints: int) -> tuple[Pair, Features, Features]:
    """Pick a reproducible pair with the required keypoint count in both images."""
    root = dataset_root(dataset)
    pairs = sorted(usable_pairs(root), key=lambda item: (item.name0, item.name1))
    if not pairs:
        raise SystemExit(f"{root} has no pairs with {keypoints} keypoints per image")

    pair = random.Random(0).choice(pairs)
    features_a = Features(*features(root, pair.name0), image_size=(IMAGE_WIDTH, IMAGE_HEIGHT))
    features_b = Features(*features(root, pair.name1), image_size=(IMAGE_WIDTH, IMAGE_HEIGHT))

    return pair, features_a, features_b
